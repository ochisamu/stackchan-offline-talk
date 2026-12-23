#include "lm_bridge.h"
#include "klm.h"
#ifdef KLM_PAIR_HINTS
#include "token_draft.h"
#endif
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool copy_model(const esp_partition_t *p,void *dest,size_t bytes) {
    const void *src=NULL;
    esp_partition_mmap_handle_t handle;
    if(esp_partition_mmap(p,0,bytes,ESP_PARTITION_MMAP_DATA,&src,&handle)!=ESP_OK)
        return esp_partition_read(p,0,dest,bytes)==ESP_OK;
    memcpy(dest,src,bytes);
    esp_partition_munmap(handle);
    return true;
}

// Only K151 opts in. The single conversation task can reuse the weights
// and workspace, resetting the KV position before every independent reply.
typedef struct {
    void *blob;
    size_t bytes;
    klm *model;
} ModelStorage;
static ModelStorage resident;

static const char *load_model(ModelStorage *storage) {
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x43, "tiny_lm");
    uint32_t header[12];
    if (!p || esp_partition_read(p, 0, header, sizeof(header)) != ESP_OK ||
#ifdef KLM_BPE
        (memcmp(header, "KLMW8v2", 8) && memcmp(header, "KLMW8v3", 8) &&
         memcmp(header, "KLMW8v4", 8) && memcmp(header, "KLMW8v5", 8)) ||
#else
        memcmp(header, "KLMW8v1", 8) ||
#endif
        header[2] < sizeof(header) || header[2] > p->size)
        return "ERROR:LM_MODEL_MISSING_OR_INVALID\n";
    if (klm_kernel_selftest()) return "ERROR:LM_KERNEL\n";
    const size_t bytes = header[2];
#ifdef KLM_S3_PROJECT
    const size_t alignment = 64;
#else
    const size_t alignment = 16;
#endif
    void *blob = heap_caps_aligned_alloc(alignment, (bytes + alignment - 1) & ~(alignment - 1), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    klm *model = blob && copy_model(p, blob, bytes) ? klm_open(blob, bytes) : NULL;
    if (!model) {
        free(blob);
        return "ERROR:LM_LOAD\n";
    }
    *storage = (ModelStorage){blob, bytes, model};
    return NULL;
}

bool lm_bridge_preload(void) {
    return resident.model || !load_model(&resident);
}

bool lm_bridge_reply(const char *question,char *answer,size_t capacity,void (*send)(const char *)) {
    return lm_bridge_reply_progress(question,answer,capacity,send,NULL);
}
bool lm_bridge_reply_progress(const char *question,char *answer,size_t capacity,void (*send)(const char *),void (*progress)(void)) {
    ModelStorage temporary = {0};
    ModelStorage *storage = resident.model ? &resident : &temporary;
    bool ok = false;
    char line[300];int ids[82],token=-1,count=0,n;int64_t begin=esp_timer_get_time();
    uint32_t before=heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    if(!answer || capacity<128 || !question || !send)return false;
    answer[0]=0;
    if (!storage->model) {
        const char *error = load_model(storage);
        if (error) { send(error); goto done; }
    }
    klm *m = storage->model;
    klm_reset(m);
    int64_t loaded=esp_timer_get_time();uint32_t during=heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    n=klm_encode(m,question,ids,82);
    if(n<0) {send("ERROR:LM_INPUT_USE_KANA_MAX80\n");goto done;}
    send("LM_RUNNING:ON_ESP32_EXPERIMENTAL\n");
    int i=0;
    while(n-i>KLM_BATCH) {
        int batch=KLM_BATCH;
        if(klm_prefill(m,ids+i,batch)<0) {send("ERROR:LM_PREFILL\n");goto done;}
        i+=batch;
        if(progress)progress();
        vTaskDelay(1);
    }
    token=klm_prompt(m,ids+i,n-i,NULL);
    int64_t first=esp_timer_get_time();
#ifdef KLM_PAIR_HINTS
    uint64_t previous=2;
#endif
    while(token>=0 && token!=3 && count<40) {
        if(progress)progress();
#ifdef KLM_PAIR_HINTS
        int draft[KLM_DRAFT_LIMIT],used=0;
        int size=draft_tokens(previous,token,draft,40-count,count ? NULL : klm_draft_state(m));
        token=klm_verify(m,draft,size,&used,NULL);
        if(token<0)break;
        for(int j=0;j<used;j++) {
            if(klm_append(m,draft[j],answer,capacity)) {token=-1;break;}
            previous=draft_push(previous,draft[j]);
            count++;
        }
#else
        if(klm_append(m,token,answer,capacity)) {token=-1;break;}
        count++;
        token=klm_step(m,token,NULL);
#endif
        vTaskDelay(1);
    }
    int64_t end=esp_timer_get_time();ok=token==3 && count>0;
    snprintf(line,sizeof(line),"LM_METRICS:load_ms=%lld prefill_ms=%lld decode_ms=%lld prompt_tokens=%d reply_tokens=%d eos=%d model_bytes=%lu workspace=%u psram_during=%lu loops=%d\n",
        (long long)((loaded-begin)/1000),(long long)((first-loaded)/1000),(long long)((end-first)/1000),n,count,token==3,
        (unsigned long)storage->bytes,(unsigned)klm_workspace_bytes(),(unsigned long)during,
#ifdef KLM_BPE
        klm_refinements(m)
#else
        0
#endif
        );send(line);
    if(ok) {send("LM_REPLY:");send(answer);send("\n");}
    else {answer[0]=0;send("ERROR:LM_GENERATION_INCOMPLETE\n");}
done:
    klm_close(temporary.model);
    free(temporary.blob);
    snprintf(line,sizeof(line),"LM_DONE:ok=%d psram_before=%lu psram_after=%u largest_after=%u\n",ok,(unsigned long)before,
        (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),(unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));send(line);
    return ok;
}
