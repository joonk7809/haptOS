#ifndef SENSATION_PROTOCOL_H
#define SENSATION_PROTOCOL_H

#ifdef ARDUINO
#include <Arduino.h>
#else
#include "../tests/mock_arduino.h"
#endif

#include <stdint.h>
#include <stddef.h>
#include <string.h>

// Canonical SensationParams packet protocol.
// Matches src/core/schemas.py SensationParams.to_bytes().

#define SENSATION_PACKET_SIZE 38
#define SENSATION_HEADER_0 0xBB
#define SENSATION_HEADER_1 0x66
#define SENSATION_VERSION 0x01

struct SensationPacket {
    float impact_intensity;
    float impact_sharpness;
    bool impact_trigger;

    float resonance_intensity;
    float resonance_brightness;
    float resonance_sustain;

    float texture_roughness;
    float texture_density;
    float texture_depth;

    float slip_speed;
    float slip_direction_x;
    float slip_direction_y;
    float slip_grip;

    float pressure_magnitude;
    float pressure_spread;

    uint8_t body_part_id;
    uint32_t timestamp_us;
};

inline uint8_t sensation_checksum(const uint8_t* data, size_t len) {
    uint8_t checksum = 0;
    for (size_t i = 0; i < len; ++i) {
        checksum ^= data[i];
    }
    return checksum;
}

inline float half_to_float(uint16_t half) {
    uint32_t sign = (half >> 15) & 0x00000001u;
    uint32_t exponent = (half >> 10) & 0x0000001Fu;
    uint32_t mantissa = half & 0x000003FFu;

    uint32_t out;
    if (exponent == 0) {
        if (mantissa == 0) {
            out = sign << 31;
        } else {
            exponent = 1;
            while ((mantissa & 0x00000400u) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x000003FFu;
            exponent = exponent + (127 - 15);
            out = (sign << 31) | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        out = (sign << 31) | 0x7F800000u | (mantissa << 13);
    } else {
        exponent = exponent + (127 - 15);
        out = (sign << 31) | (exponent << 23) | (mantissa << 13);
    }

    float result;
    memcpy(&result, &out, sizeof(result));
    return result;
}

inline uint16_t read_u16_le(const uint8_t* ptr) {
    return static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0]) |
           (static_cast<uint32_t>(ptr[1]) << 8) |
           (static_cast<uint32_t>(ptr[2]) << 16) |
           (static_cast<uint32_t>(ptr[3]) << 24);
}

inline bool parse_sensation_packet(const uint8_t* buffer, SensationPacket* packet) {
    if (buffer[0] != SENSATION_HEADER_0 || buffer[1] != SENSATION_HEADER_1) {
        return false;
    }

    if (buffer[2] != SENSATION_VERSION) {
        return false;
    }

    if (sensation_checksum(buffer, SENSATION_PACKET_SIZE - 1) != buffer[SENSATION_PACKET_SIZE - 1]) {
        return false;
    }

    packet->body_part_id = buffer[3];
    packet->timestamp_us = read_u32_le(buffer + 4);

    size_t offset = 8;
    packet->impact_intensity = half_to_float(read_u16_le(buffer + offset));
    offset += 2;
    packet->impact_sharpness = half_to_float(read_u16_le(buffer + offset));
    offset += 2;
    packet->impact_trigger = buffer[offset] != 0;
    offset += 1;

    packet->resonance_intensity = half_to_float(read_u16_le(buffer + offset));
    offset += 2;
    packet->resonance_brightness = half_to_float(read_u16_le(buffer + offset));
    offset += 2;
    packet->resonance_sustain = half_to_float(read_u16_le(buffer + offset));
    offset += 2;

    packet->texture_roughness = half_to_float(read_u16_le(buffer + offset));
    offset += 2;
    packet->texture_density = half_to_float(read_u16_le(buffer + offset));
    offset += 2;
    packet->texture_depth = half_to_float(read_u16_le(buffer + offset));
    offset += 2;

    packet->slip_speed = half_to_float(read_u16_le(buffer + offset));
    offset += 2;
    packet->slip_direction_x = half_to_float(read_u16_le(buffer + offset));
    offset += 2;
    packet->slip_direction_y = half_to_float(read_u16_le(buffer + offset));
    offset += 2;
    packet->slip_grip = half_to_float(read_u16_le(buffer + offset));
    offset += 2;

    packet->pressure_magnitude = half_to_float(read_u16_le(buffer + offset));
    offset += 2;
    packet->pressure_spread = half_to_float(read_u16_le(buffer + offset));

    return true;
}

#endif
