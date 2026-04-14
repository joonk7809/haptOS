#include "../tests/mock_arduino.h"
#include "../firmware/sensation_protocol.h"

#include <fstream>
#include <stdio.h>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: verify_sensation_protocol <packet-file>\n");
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

    printf("BODY_PART=%u\n", packet.body_part_id);
    printf("TIMESTAMP=%u\n", packet.timestamp_us);
    printf("IMPACT_INTENSITY=%.6f\n", packet.impact_intensity);
    printf("IMPACT_TRIGGER=%d\n", packet.impact_trigger ? 1 : 0);
    printf("TEXTURE_DEPTH=%.6f\n", packet.texture_depth);
    printf("SLIP_DIR_X=%.6f\n", packet.slip_direction_x);
    printf("SLIP_DIR_Y=%.6f\n", packet.slip_direction_y);
    printf("PRESSURE_MAG=%.6f\n", packet.pressure_magnitude);
    return 0;
}
