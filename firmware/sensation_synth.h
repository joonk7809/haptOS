#ifndef SENSATION_SYNTH_H
#define SENSATION_SYNTH_H

#include "sensation_protocol.h"

struct SemanticSynthState {
    float impact_amplitude;
    float impact_frequency_hz;
    float impact_decay_ms;
    bool impact_trigger;

    float resonance_amplitude;
    float resonance_frequency_hz;
    float resonance_decay_ms;

    float texture_center_hz;
    float texture_osc_amplitude;
    float texture_noise_amplitude;

    float slip_modulation_hz;
    float slip_amplitude;
    float slip_direction_x;
    float slip_direction_y;

    float pressure_gain;
};

inline float synth_clamp(float value, float min_value, float max_value) {
    if (value < min_value) return min_value;
    if (value > max_value) return max_value;
    return value;
}

inline float synth_lerp(float start, float end, float t) {
    return start + (end - start) * t;
}

inline SemanticSynthState sensation_to_synth(const SensationPacket& sensation) {
    SemanticSynthState state;
    memset(&state, 0, sizeof(state));

    state.impact_amplitude = synth_clamp(sensation.impact_intensity, 0.0f, 1.0f);
    state.impact_frequency_hz = synth_lerp(20.0f, 500.0f, synth_clamp(sensation.impact_sharpness, 0.0f, 1.0f));
    state.impact_decay_ms = synth_lerp(50.0f, 2.0f, synth_clamp(sensation.impact_sharpness, 0.0f, 1.0f));
    state.impact_trigger = sensation.impact_trigger;

    state.resonance_amplitude = synth_clamp(sensation.resonance_intensity, 0.0f, 1.0f);
    state.resonance_frequency_hz = synth_lerp(20.0f, 500.0f, synth_clamp(sensation.resonance_brightness, 0.0f, 1.0f));
    state.resonance_decay_ms = synth_lerp(5.0f, 200.0f, synth_clamp(sensation.resonance_sustain, 0.0f, 1.0f));

    float roughness = synth_clamp(sensation.texture_roughness, 0.0f, 1.0f);
    float density = synth_clamp(sensation.texture_density, 0.0f, 1.0f);
    float depth = synth_clamp(sensation.texture_depth, 0.0f, 1.0f);
    state.texture_center_hz = synth_lerp(20.0f, 500.0f, density);
    state.texture_osc_amplitude = depth * (0.15f + 0.35f * roughness);
    state.texture_noise_amplitude = depth * (0.10f + 0.25f * roughness);

    float slip_speed = synth_clamp(sensation.slip_speed, 0.0f, 1.0f);
    state.slip_modulation_hz = synth_lerp(20.0f, 140.0f, slip_speed);
    state.slip_amplitude = slip_speed * (0.25f + 0.25f * synth_clamp(sensation.slip_grip, 0.0f, 1.0f));
    state.slip_direction_x = sensation.slip_direction_x;
    state.slip_direction_y = sensation.slip_direction_y;

    float pressure = synth_clamp(sensation.pressure_magnitude, 0.0f, 1.0f);
    float spread = synth_clamp(sensation.pressure_spread, 0.0f, 1.0f);
    state.pressure_gain = pressure * (0.75f + 0.25f * spread);

    return state;
}

#endif
