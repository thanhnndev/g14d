// Minimal C ABI over WebRTC AudioProcessing 1.x (system `webrtc-audio-processing-1`).
// Capture path only: noise suppression (+ optional high-pass), mono, 48 kHz, 10 ms frames.
#include <modules/audio_processing/include/audio_processing.h>

extern "C" {

struct g14_apm { webrtc::AudioProcessing* apm; };

// level: 0 low, 1 moderate, 2 high, 3 very high. hpf: 0/1.
g14_apm* g14_apm_new(int level, int hpf) {
    webrtc::AudioProcessing* apm = webrtc::AudioProcessingBuilder().Create();
    if (!apm) return nullptr;
    apm->AddRef();  // Create() hands out a ref-counted object with count 0.
    webrtc::AudioProcessing::Config cfg;
    cfg.pipeline.maximum_internal_processing_rate = 48000;
    cfg.high_pass_filter.enabled = hpf != 0;
    cfg.noise_suppression.enabled = true;
    cfg.noise_suppression.level =
        static_cast<webrtc::AudioProcessing::Config::NoiseSuppression::Level>(level);
    cfg.residual_echo_detector.enabled = false;
    apm->ApplyConfig(cfg);
    apm->Initialize();
    return new g14_apm{apm};
}

// 480 samples in, 480 out, float in [-1, 1]. Returns the APM error code (0 = ok).
int g14_apm_process(g14_apm* h, const float* in, float* out) {
    webrtc::StreamConfig sc(48000, 1, false);
    const float* src[1] = {in};
    float* dst[1] = {out};
    return h->apm->ProcessStream(src, sc, sc, dst);
}

void g14_apm_free(g14_apm* h) {
    if (!h) return;
    h->apm->Release();
    delete h;
}

}
