# ADR: Robotics Semantics Middleware Boundary

## Status
Accepted

## Context
HAPTOS is a tactile semantics platform. It converts contact physics into structured, hardware-agnostic sensations. As we expand into robotics, we face a risk of scope creep. We must prevent robot-specific logic from leaking into the core semantic runtime.

## Decision
HAPTOS remains a semantics middleware. Robot policies, reinforcement learning logic, and action spaces stay out of the core repository.

### 1. Authoritative Middleware Role
HAPTOS owns the translation from contact physics to tactile semantics. It doesn't own the robot's intent or its motor control. The pipeline remains:
`ContactPatch` (Physics) -> `SensationParams` (Semantics) -> `SynthesisCommand` (Hardware).

### 2. Extension Seams
We define two explicit seams for robotics integration. These seams must live outside the core `src/` runtime modules.

- **sensor ingress adapter**: This component maps robot-specific sensor data into the canonical `ContactPatch` format. It handles tactile skins, F/T sensors, and other raw inputs.
- **controller observation adapter**: This component maps `SensationParams` into the observation space of a robot controller or RL policy. It provides the tactile meaning the robot needs to make decisions.

### 3. Logic Restrictions
The core `src/` directory is forbidden from containing:
- Robot action spaces or torque commands.
- Reinforcement learning reward functions.
- Policy networks or control loops.
- Robot-specific kinematics or URDF processing.

### 4. Schema Freeze
`SensationParams` is frozen for the first robotics proving phase. We will maintain strict compatibility with the 38-byte binary format.
- Header: `0xBB 0x66`
- Version: `0x01`
- Size: 38 bytes
- Content: 14 normalized float16 values.

Any robotics-specific data must be mapped into this existing schema or handled outside the HAPTOS pipeline.

## Non-Goals
- Building a robot control framework.
- Implementing specific RL algorithms.
- Managing robot-wide state beyond contact events.

## Allowed Extension Seams
Robotics extensions use the `sensor ingress adapter` to feed data into HAPTOS. They use the `controller observation adapter` to consume tactile meaning. These adapters act as the translation layer between the robot's specific hardware and the HAPTOS semantic standard.

## Consequences
- **Stability**: Robotics teams can build on a stable semantic API.
- **Portability**: Tactile policies trained on HAPTOS semantics will transfer across different robot hardware.
- **Focus**: The core team stays focused on tactile perception and synthesis.
- **Integration**: New robots only need to implement the two named adapters to gain HAPTOS support.
