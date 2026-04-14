/*
 * HaptosSemanticReceiver.ino - Canonical SensationParams Receiver
 *
 * Receives 38-byte SensationParams packets over serial, decodes them with
 * firmware/sensation_protocol.h, and maps them into a simple synthesis state
 * using firmware/sensation_synth.h.
 *
 * This is the canonical firmware receiver boundary for the v2 semantic path.
 * It does not perform on-device neural inference.
 *
 * Physical hardware behavior remains experimental until validated on-device.
 */

#include <Audio.h>
#include <Wire.h>
#include <SPI.h>

#include "sensation_protocol.h"
#include "sensation_synth.h"

#define SERIAL_BAUD 115200
#define SYNTH_RATE_HZ 2000
#define SYNTH_INTERVAL_US 500

AudioSynthWaveformSine impactOsc;
AudioSynthWaveformSine resonanceOsc;
AudioSynthWaveformSine textureOsc;
AudioSynthNoiseWhite textureNoise;
AudioSynthWaveformSine slipOsc;
AudioMixer4 mixer1;
AudioMixer4 mixer2;
AudioMixer4 finalMix;
AudioAmplifier pressureGain;
AudioOutputI2S i2sOutput;

AudioConnection pc1(impactOsc, 0, mixer1, 0);
AudioConnection pc2(resonanceOsc, 0, mixer1, 1);
AudioConnection pc3(textureOsc, 0, mixer1, 2);
AudioConnection pc4(textureNoise, 0, mixer1, 3);
AudioConnection pc5(slipOsc, 0, mixer2, 0);
AudioConnection pc6(mixer1, 0, finalMix, 0);
AudioConnection pc7(mixer2, 0, finalMix, 1);
AudioConnection pc8(finalMix, 0, pressureGain, 0);
AudioConnection pc9(pressureGain, 0, i2sOutput, 0);
AudioConnection pc10(pressureGain, 0, i2sOutput, 1);

uint8_t packetBuffer[SENSATION_PACKET_SIZE];
int packetIndex = 0;
bool packetReady = false;

unsigned long packetsReceived = 0;
unsigned long packetsDropped = 0;
unsigned long lastSynthTime = 0;

SensationPacket latestPacket;
SemanticSynthState currentState;

void applySemanticState(const SemanticSynthState& state) {
    impactOsc.frequency(state.impact_frequency_hz);
    impactOsc.amplitude(state.impact_trigger ? state.impact_amplitude : 0.0f);

    resonanceOsc.frequency(state.resonance_frequency_hz);
    resonanceOsc.amplitude(state.resonance_amplitude);

    textureOsc.frequency(state.texture_center_hz);
    textureOsc.amplitude(state.texture_osc_amplitude);
    textureNoise.amplitude(state.texture_noise_amplitude);

    slipOsc.frequency(state.slip_modulation_hz);
    slipOsc.amplitude(state.slip_amplitude);

    mixer1.gain(0, 0.8f);
    mixer1.gain(1, 0.5f);
    mixer1.gain(2, 0.4f);
    mixer1.gain(3, 0.25f);

    mixer2.gain(0, 0.35f);
    finalMix.gain(0, 0.75f);
    finalMix.gain(1, 0.40f);

    pressureGain.gain(state.pressure_gain);
}

void setup() {
    Serial.begin(SERIAL_BAUD);
    while (!Serial && millis() < 3000);

    Serial.println("=========================================");
    Serial.println("  HAPTOS Semantic Receiver");
    Serial.println("  Waiting for SensationParams packets...");
    Serial.println("=========================================");
    Serial.print("Packet size: ");
    Serial.print(SENSATION_PACKET_SIZE);
    Serial.println(" bytes");

    AudioMemory(20);

    impactOsc.amplitude(0.0f);
    resonanceOsc.amplitude(0.0f);
    textureOsc.amplitude(0.0f);
    textureNoise.amplitude(0.0f);
    slipOsc.amplitude(0.0f);
    pressureGain.gain(0.0f);

    memset(&latestPacket, 0, sizeof(latestPacket));
    memset(&currentState, 0, sizeof(currentState));

    Serial.println("Ready.\n");
}

void loop() {
    unsigned long now = micros();

    while (Serial.available() > 0) {
        uint8_t byte = Serial.read();

        if (packetIndex == 0) {
            if (byte == SENSATION_HEADER_0) {
                packetBuffer[packetIndex++] = byte;
            }
        } else if (packetIndex == 1) {
            if (byte == SENSATION_HEADER_1) {
                packetBuffer[packetIndex++] = byte;
            } else {
                packetIndex = 0;
            }
        } else {
            packetBuffer[packetIndex++] = byte;
            if (packetIndex >= SENSATION_PACKET_SIZE) {
                packetReady = true;
                packetIndex = 0;
            }
        }
    }

    if (packetReady) {
        packetReady = false;
        if (parse_sensation_packet(packetBuffer, &latestPacket)) {
            currentState = sensation_to_synth(latestPacket);
            packetsReceived++;
        } else {
            packetsDropped++;
        }
    }

    if (now - lastSynthTime >= SYNTH_INTERVAL_US) {
        lastSynthTime = now;
        applySemanticState(currentState);
    }
}
