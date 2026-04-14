# HAPTOS Mission

## Ground Truth

HAPTOS exists to make touch a computable medium for embodied intelligence and human-computer interaction.

Our belief is simple:

- Touch is not a cosmetic output channel.
- Tactility is not only for immersion.
- Physical contact carries structured information that embodied systems can use.

Vision, language, and audio are already treated as major channels for computation and interface design. Touch should join that set.

The role of HAPTOS is to build the abstraction layer that makes this possible:

```text
contact physics -> tactile semantics -> device-specific haptic actuation
```

In other words, we want developers and systems to work with tactile semantics as a stable programmable primitive, not as ad hoc motor commands.

## Mission

Our mission is to translate contact physics into structured tactile semantics so that touch becomes a practical, expressive, and scalable medium for embodied systems.

The durable asset is the semantic layer itself.
Embodied intelligence is the first proving ground for that layer.
Human haptics is a major long-term destination for it.

That means we are not building two unrelated things.
We are building one contact-to-semantics contract that can later be encoded into different machinery, firmware, and interface contexts.

This mission has two strategic outcomes:

1. Make touch useful for embodied intelligence.
   Touch should improve contact understanding, control, manipulation, and action in real physical settings.

2. Make haptics useful and immersive for humans.
   Haptics should improve practical interaction first, and deepen presence and material believability second.

Practicality comes first. Immersion matters because believable touch improves learning, intuition, and trust, but it should not come at the cost of utility.

## First Principles

### 1. Tactility is an information channel

Touch conveys impact, pressure, slip, texture, compliance, weight, and material change. These are not side effects. They are information.

If embodied intelligence can perceive or produce structured tactile signals, it can:

- understand contact events more richly
- guide action more precisely
- communicate non-visually and non-verbally
- reduce dependence on overloaded visual and audio channels

### 2. Physics is necessary but not sufficient

Raw contact physics does not equal human sensation.

Humans do not perceive force, vibration, and surface interaction linearly. A useful tactile interface must preserve physical truth while mapping it into perceptual truth.

That is why HAPTOS should sit between simulation or sensing and actuator output, rather than collapsing directly from physics into hardware commands.

### 3. The shared asset is semantic, not hardware-specific

What should remain stable across models, devices, firmware, and applications is the tactile meaning layer.

What can vary downstream:

- actuator type
- driver implementation
- packet format
- firmware behavior
- calibration details
- task-specific policies

What must stay legible upstream and in the middle:

- contact-grounded inputs
- structured tactile semantics
- measurable system behavior

### 4. Abstraction is what makes the ecosystem possible

If every device, simulation, robot, and application uses its own custom haptic logic, haptics stays fragmented and brittle.

A shared abstraction layer is what allows:

- portability across actuator types
- reusable tooling and models
- consistent developer APIs
- durable datasets and evaluation
- long-term platform growth instead of demo-by-demo reinvention

### 5. Touch should serve action

The highest-value haptics are not decorative buzzes. They help a person or agent do something better.

We should bias toward systems that improve:

- manipulation
- locomotion
- alerting
- guidance
- embodiment
- remote operation
- accessibility
- training and skill transfer

### 6. Believability matters

For haptics to become a major interface component, it cannot feel arbitrary.

Users should be able to form stable intuitions such as:

- rough things feel rough
- heavier contact feels heavier
- slipping feels different from stable grasp
- body location changes what should be felt

The system does not need perfect physical reconstruction. It does need perceptual coherence.

## What HAPTOS Is

HAPTOS is a tactile semantics layer for touch.

It should become the place where:

- contact events are represented in a physically grounded way
- tactile semantics are represented in a hardware-agnostic way
- body-specific and context-specific shaping is applied
- hardware translation happens deterministically and predictably

The core product is not a single device.
The core product is the representation and runtime that lets many devices and applications speak touch coherently.

Embodied intelligence is the fastest strategic wedge because it lets us research and iterate before human-facing haptics is fully validated at product quality.

## What HAPTOS Is Not

HAPTOS is not:

- a collection of canned vibration effects
- a device-specific motor driver masquerading as a platform
- a pure physics engine
- a pure generative model detached from contact reality
- an immersion-only novelty stack

If we drift toward those, we are leaving the mission.

## Non-Negotiable Design Principles

### Keep the core representation hardware-agnostic

The main semantic object should represent tactile meaning, not motor instructions.

### Preserve physical grounding

The system should begin from contact, force, motion, material, and body context, not from arbitrary effect triggers.

### Optimize for perceptual truth

The correct output is what a user should meaningfully feel, not what the raw sensor or simulator measured most literally.

### Separate learned perception from deterministic translation

Learning should model the hard perceptual mapping.
Deterministic layers should handle body adaptation, safety, and device translation where explicit control matters.

### Keep one mission with different evidence bars

The core mission does not change between embodied intelligence and human HCI.

What changes is the acceptance bar:

- for embodied intelligence, black-box approaches are acceptable if they stay contact-grounded and measurable
- for human-facing haptics, perceptual validation, comfort, consistency, and trust must be demonstrated much more rigorously

### Prefer composable primitives over effect libraries

Impact, resonance, texture, slip, and pressure are better building blocks than a growing list of named presets.

### Design for evaluation, not only demos

Every major layer should be measurable for fidelity, latency, stability, controllability, and transfer across bodies and hardware.

### Build for real tasks

Every architecture decision should be legible in terms of what it unlocks for manipulation, telepresence, XR, robotics, accessibility, or training.

## Decision Filter

When we evaluate roadmap or architecture choices, we should ask:

1. Does this help make touch a first-class interface primitive?
2. Does it strengthen the abstraction from contact physics to tactile semantics?
3. Does it increase practical usefulness, immersive believability, or both?
4. Does it generalize across bodies, contexts, and hardware?
5. Does it move us toward a durable platform instead of a one-off demo?
6. Does it improve our ability to measure tactile quality and task value?

If the answer to most of these is no, it is probably drift.

## Product North Star

The long-term success condition for HAPTOS is:

Developers, robots, simulators, and interactive systems can treat touch the way modern systems treat graphics and audio: as a programmable, expressive, portable medium with clear semantics.

At that point, haptics becomes:

- a serious medium for embodied intelligence
- a serious output for interface design
- a serious control surface for practical computing

## Working Thesis

If we can make tactile semantics a stable abstraction above contact physics and below application intent, then touch can become a major medium for embodied intelligence and human-computer interaction.

That is the ground truth mission.
