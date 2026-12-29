#include "lm_bridge.h"
#include "klm.h"
#ifdef KLM_WIDE6
#include "klm_w6.h"
#endif
#ifdef KLM_PAIR_HINTS
#include "token_draft.h"
#include "turn_memory.h"
static TurnMemory memory;
void lm_bridge_forget(void) { memory = (TurnMemory){0}; }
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
#include "spi_flash_mmap.h"
#include "esp_rom_crc.h"
#include "esp_flash.h"
// The optional extension is outside the kome-30k weights. Map it last,
// after the ASR and voice mappings. Never expand into the speech heap.
bool lm_flash_attach(void) {
    static spi_flash_mmap_handle_t handle;
    static bool attached;
    if(attached)return true;
    if(!resident.model || ((const uint32_t *)resident.blob)[9]!=0x65fe24d2u)return false;
    _Static_assert(KLM_EXT_BYTES <= 0x110000, "extension out of bounds");
    const void *address=NULL;
    if(spi_flash_mmap(0x290000,0x399000-0x290000+KLM_THIRD_BYTES,SPI_FLASH_MMAP_DATA,&address,&handle)!=ESP_OK)return false;
    if(!klm_attach(resident.model,address,KLM_EXT_BYTES)) {
        spi_flash_munmap(handle);
        return false;
    }
    // This window only exists on the K151 v0.10 layout.
    // Keep the old experts if the optional pack is missing or invalid.
    _Static_assert(0x399000 + KLM_THIRD_BYTES <= 0x3d9000,"overlap");
    _Static_assert(0x290000 + KLM_EXT_BYTES <= 0x399000,"overlap");
    // One mapping including the original optional bank, required when
    // restoring it after a turn that used the fourth set of projections.
    const uint8_t *pack=(const uint8_t *)address+(0x399000-0x290000);
    klm_add_third(resident.model,pack,KLM_THIRD_BYTES);
    // The pure kome-30k voice ends at 0x227ea0. Leave the existing
    // ASR, token tables, dialogue and voice mappings resident.
    static spi_flash_mmap_handle_t jh[2];
    const void *bank[2]={NULL,NULL};
    const unsigned offset[2]={0x230000,0x9b0000};
    unsigned len[2]={0};
    int mapped=0;
    for(int i=0;i<2;i++){
        if(spi_flash_mmap(offset[i],0x50000,SPI_FLASH_MMAP_DATA,&bank[i],&jh[i])!=ESP_OK)break;
        mapped++;
        const uint32_t *header=(const uint32_t*)bank[i];
        unsigned size=header[1];
        if(size<16 || size>0x50000 || esp_rom_crc32_le(0,(const uint8_t*)bank[i]+16,size-16)!=header[2])break;
        len[i]=size;
    }
    if(!klm_journal(resident.model,bank[0],len[0],bank[1],len[1])){
        for(int i=0;i<mapped;i++)spi_flash_munmap(jh[i]);
    }
    extern const uint8_t expert105[] asm("_binary_c105_bin_start");
    static spi_flash_mmap_handle_t newHandle;
    const void *mem105=NULL;
    if(spi_flash_mmap(0xe30000,0xb000+369024,SPI_FLASH_MMAP_DATA,&mem105,&newHandle)==ESP_OK){
        const uint8_t *extra=(const uint8_t*)mem105+0xb000;
        if(esp_rom_crc32_le(0,extra+16,369008)!=((const uint32_t*)extra)[2] ||
           !klm_add105(resident.model,expert105,extra))
            spi_flash_munmap(newHandle);
    }
    attached=true;
    return true;
}

static const char *load_model(ModelStorage *storage) {
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x43, "tiny_lm");
    uint32_t header[12];
    if (!p || esp_partition_read(p, 0, header, sizeof(header)) != ESP_OK ||
#ifdef KLM_WIDE6
        memcmp(header, "KLMW6v1", 8) || header[2] != KLM_PACKED_BYTES ||
#elif defined(KLM_BPE)
        (memcmp(header, "KLMW8v2", 8) && memcmp(header, "KLMW8v3", 8) &&
         memcmp(header, "KLMW8v4", 8) && memcmp(header, "KLMW8v5", 8)) ||
#else
        memcmp(header, "KLMW8v1", 8) ||
#endif
        header[2] < sizeof(header) || header[2] > p->size)
        return "ERROR:LM_MODEL_MISSING_OR_INVALID\n";
    if (klm_kernel_selftest()) return "ERROR:LM_KERNEL\n";
#ifdef KLM_WIDE6
    const size_t bytes = KLM_EXPANDED_BYTES;
#else
    const size_t bytes = header[2];
#endif
#ifdef KLM_S3_PROJECT
    const size_t alignment = 64;
#else
    const size_t alignment = 16;
#endif
    void *blob = heap_caps_aligned_alloc(alignment, (bytes + alignment - 1) & ~(alignment - 1), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    bool loaded = blob && copy_model(p, blob, header[2]);
#ifdef KLM_WIDE6
    if (loaded) loaded = klm_unpack_w6(blob, bytes);
#endif
    klm *model = loaded ? klm_open(blob, bytes) : NULL;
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
static bool generate(bool chat,const char *question,char *answer,size_t capacity,void (*send)(const char *),void (*progress)(void)) {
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
#ifdef KLM_PAIR_HINTS
    // Only the paired v5 weights were trained on the additional delimiters.
    chat = chat && storage == &resident && ((const uint32_t*)storage->blob)[9] == TURN_MODEL_ID;
#else
    (void)chat;
#endif
    int64_t loaded=esp_timer_get_time();uint32_t during=heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    n=klm_encode(m,question,ids,82);
    if(n<0) {send("ERROR:LM_INPUT_USE_KANA_MAX80\n");goto done;}
    send("LM_RUNNING:ON_ESP32_EXPERIMENTAL\n");
    int i=0;
#ifdef KLM_PAIR_HINTS
    int prefix = 0, original = n;
    if (chat) {
        prefix = turn_prepare(&memory, m, ids, n, loaded, &i);
        n += prefix;
    } else {
        lm_bridge_forget();
        klm_reset(m);
    }
#else
    klm_reset(m);
#endif
#ifdef KLM_PAIR_HINTS
    int retryBase=0;
pass:
    klm_baseline(m,retryBase);
    int lastId=-1,runLength=0;
#endif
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
        int size=klm_path(m)>=8?new_draft(previous,token,draft,40-count):klm_path(m)>=6?journal_draft(previous,token,draft,40-count):klm_path(m)==5?follow_draft(memory.scene,previous,token,draft,40-count):klm_path(m)==4?wide_draft(previous,token,draft,40-count):klm_path(m)?ext_draft(previous,token,draft,40-count):draft_tokens(previous,token,draft,40-count,count ? NULL : klm_draft_state(m));
        token=klm_verify(m,draft,size,&used,NULL);
        if(token<0)break;
        for(int j=0;j<used;j++) {
            runLength=lastId==draft[j]?runLength+1:1;
            lastId=draft[j];
            if(runLength>=4 && klm_path(m)>=6){token=-1;break;}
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
#ifdef KLM_PAIR_HINTS
    // Nothing has been sent to the display or TTS. Retry at most once.
    if((token!=3 || !count) && !retryBase && !prefix && klm_path(m)>=6){
        retryBase=1;
        answer[0]=0;i=count=0;
        klm_reset(m);
        goto pass;
    }
    klm_baseline(m,0);
#endif
    int64_t end=esp_timer_get_time();ok=token==3 && count>0;
    snprintf(line,sizeof(line),"LM_METRICS:load_ms=%lld prefill_ms=%lld decode_ms=%lld prompt_tokens=%d reply_tokens=%d eos=%d model_bytes=%lu workspace=%u psram_during=%lu loops=%d path=%d\n",
        (long long)((loaded-begin)/1000),(long long)((first-loaded)/1000),(long long)((end-first)/1000),n,count,token==3,
        (unsigned long)storage->bytes,(unsigned)klm_workspace_bytes(),(unsigned long)during,
#ifdef KLM_BPE
        klm_refinements(m),klm_path(m)
#else
        0,0
#endif
        );send(line);
#ifdef KLM_PAIR_HINTS
    if(ok && chat) turn_save(&memory,m,ids+prefix,original,prefix,answer,end);
#endif
    if(ok) {send("LM_REPLY:");send(answer);send("\n");}
    else {answer[0]=0;send("ERROR:LM_GENERATION_INCOMPLETE\n");}
done:
#ifdef KLM_PAIR_HINTS
    if(storage->model)klm_baseline(storage->model,0);
#endif
#ifdef KLM_PAIR_HINTS
    if (!ok) lm_bridge_forget();
#endif
    klm_close(temporary.model);
    free(temporary.blob);
    snprintf(line,sizeof(line),"LM_DONE:ok=%d psram_before=%lu psram_after=%u largest_after=%u\n",ok,(unsigned long)before,
        (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),(unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));send(line);
    return ok;
}

bool lm_bridge_reply_progress(const char *question,char *answer,size_t capacity,void (*send)(const char *),void (*progress)(void)) {
    return generate(false,question,answer,capacity,send,progress);
}
#ifdef KLM_PAIR_HINTS
bool lm_bridge_chat(const char *question,char *answer,size_t capacity,void (*send)(const char *),void (*progress)(void)) {
    return generate(true,question,answer,capacity,send,progress);
}
#endif
