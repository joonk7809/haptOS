#include "../tests/mock_arduino.h"
#include "../firmware/sensation_protocol.h"
#include "../firmware/sensation_synth.h"

#include <fstream>
#include <stdio.h>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: verify_sensation_synth <packet-file>\n");
        return 2;
    }

    std::ifstream input(argv[1], std::ios::binary);
    if (!input.good()) {
        fprintf(stderr, "failed to open packet file\n");
        return 3;
    }

    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (bytes.size() != SENSATION_PACKET_SIZE) {
        fprintf(stderr, "unexpected packet size: %zu\n", bytes.size());
        return 4;
    }

    SensationPacket packet;
    if (!parse_sensation_packet(bytes.data(), &packet)) {
        fprintf(stderr, "parse failed\n");
        return 5;
    }

    SemanticSynthState state = sensation_to_synth(packet);
    printf("IMPACT_FREQ=%.6f\n", state.impact_frequency_hz);
    printf("RESONANCE_FREQ=%.6f\n", state.resonance_frequency_hz);
    printf("TEXTURE_FREQ=%.6f\n", state.texture_center_hz);
    printf("TEXTURE_OSC_AMP=%.6f\n", state.texture_osc_amplitude);
    printf("PRESSURE_GAIN=%.6f\n", state.pressure_gain);
    printf("SLIP_FREQ=%.6f\n", state.slip_modulation_hz);
    printf("IMPACT_TRIGGER=%d\n", state.impact_trigger ? 1 : 0);
    return 0;
}
