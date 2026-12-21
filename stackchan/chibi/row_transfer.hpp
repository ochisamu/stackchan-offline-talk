#pragma once
#include "tile_layout.hpp"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "esp_cache.h"
#include "esp_private/gdma.h"
#include "esp_memory_utils.h"
#include "hal/dma_types.h"

namespace chibi {
// LM and TTS run serially on the same task. Reuse the same pair of channels
// across layers and utterances. Releasing and reclaiming them at each
// layer interferes with the speaker's I2S setup on K151.
class RowTransfer {
    static constexpr int limit = transferRows;
    gdma_channel_handle_t tx = nullptr, rx = nullptr;
    dma_descriptor_t *links = nullptr;
    SemaphoreHandle_t done = nullptr;
    bool busy = false, failed = false, badEof = false;
    bool connectedTx = false, connectedRx = false;

    static bool complete(gdma_channel_handle_t, gdma_event_data_t *event, void *arg) {
        auto &self = *static_cast<RowTransfer *>(arg);
        self.badEof = !event->flags.normal_eof || event->flags.abnormal_eof;
        BaseType_t wake = pdFALSE;
        xSemaphoreGiveFromISR(self.done, &wake);
        return wake == pdTRUE;
    }

    bool attempted = false, ready = false;
    bool setup() {
        links = static_cast<dma_descriptor_t *>(heap_caps_calloc(
            2 * limit, sizeof(dma_descriptor_t), MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL));
        done = xSemaphoreCreateBinary();
        if (!links || !done)
            return false;
        gdma_channel_alloc_config_t cfg{};
        cfg.flags.reserve_sibling = true;
        cfg.direction = GDMA_CHANNEL_DIRECTION_TX;
        if (gdma_new_ahb_channel(&cfg, &tx) != ESP_OK)
            return false;
        cfg.flags.reserve_sibling = false;
        cfg.direction = GDMA_CHANNEL_DIRECTION_RX;
        cfg.sibling_chan = tx;
        if (gdma_new_ahb_channel(&cfg, &rx) != ESP_OK)
            return false;
        uint32_t mask = 0;
        gdma_get_free_m2m_trig_id_mask(tx, &mask);
        if (!mask)
            return false;
        auto trigger = GDMA_MAKE_TRIGGER(GDMA_TRIG_PERIPH_M2M, 0);
        trigger.instance_id = __builtin_ctz(mask);
        connectedRx = gdma_connect(rx, trigger) == ESP_OK;
        connectedTx = gdma_connect(tx, trigger) == ESP_OK;
        if (!connectedRx || !connectedTx)
            return false;
        gdma_strategy_config_t strategy{};
        strategy.owner_check = strategy.auto_update_desc = strategy.eof_till_data_popped = true;
        gdma_transfer_config_t transfer{};
        transfer.max_data_burst_size = 64;
        transfer.access_ext_mem = true;
        for (auto ch : {tx, rx})
            if (gdma_apply_strategy(ch, &strategy) != ESP_OK || gdma_config_transfer(ch, &transfer) != ESP_OK)
                return false;
        gdma_rx_event_callbacks_t cb{};
        cb.on_recv_eof = complete;
        return gdma_register_rx_event_callbacks(rx, &cb, this) == ESP_OK;
    }

  public:
    bool ok() const { return !failed; }
    bool open() {
        if (!attempted) {
            attempted = true;
            ready = setup();
            if (!ready) {
                if (connectedTx) gdma_disconnect(tx);
                if (connectedRx) gdma_disconnect(rx);
                if (tx) gdma_del_channel(tx);
                if (rx) gdma_del_channel(rx);
                if (done) vSemaphoreDelete(done);
                free(links);
            }
        }
        return ready && !failed;
    }
    void wait() {
        if (!busy)
            return;
        if (xSemaphoreTake(done, pdMS_TO_TICKS(100)) != pdTRUE || badEof) {
            gdma_stop(tx);
            gdma_stop(rx);
            failed = true;
        }
        busy = false;
    }
  private:
    int queued = 0;

  public:
    void add(const void *src, void *dst, int bytes) {
        if (queued == limit || busy || bytes <= 0 || bytes >= 4096 || (bytes & 63)) {
            failed = true;
            return;
        }
        auto &a = links[queued], &b = links[limit + queued];
        a.dw0.size = a.dw0.length = b.dw0.size = bytes;
        b.dw0.length = 0;
        a.dw0.suc_eof = b.dw0.suc_eof = 0;
        a.buffer = const_cast<void *>(src);
        b.buffer = dst;
        a.next = &a + 1;
        b.next = &b + 1;
        a.dw0.owner = b.dw0.owner = 1;
        ++queued;
    }
    void start() {
        if (!queued || failed)
            return;
        links[queued - 1].dw0.suc_eof = 1;
        links[queued - 1].next = links[limit + queued - 1].next = nullptr;
        queued = 0;
        asm volatile("memw" ::: "memory");
        if (gdma_start(rx, intptr_t(links + limit)) != ESP_OK || gdma_start(tx, intptr_t(links)) != ESP_OK) {
            gdma_stop(rx);
            failed = true;
        } else {
            busy = true;
        }
    }
};

inline RowTransfer transfers;
} // namespace chibi
