from src.core.schemas import ContactPatch, FilteredContact
from src.models.nn_v2 import NeuralRenderer_v2
from src.routing.contact_prioritizer import ContactPrioritizer
from src.routing.somatotopic_router import Homunculus
from src.inference.batched_renderer import BatchedNeuralRenderer
from src.inference.scalable_renderer import ScalableNeuralRenderer


def make_contact(
    body_part_id: int,
    force_normal: float,
    timestamp_us: int,
    cue_mask: int = FilteredContact.CUE_ALL,
    rendering_tier: int = 1,
    force_shear=(0.0, 0.0),
    velocity=(0.0, 0.0, 0.0),
    material_hint: int = 1,
) -> FilteredContact:
    return FilteredContact(
        patch=ContactPatch(
            body_part_id=body_part_id,
            force_normal=force_normal,
            force_shear=force_shear,
            velocity=velocity,
            contact_area=0.0001,
            material_hint=material_hint,
            timestamp_us=timestamp_us,
        ),
        rendering_tier=rendering_tier,
        cue_mask=cue_mask,
    )


def test_contact_prioritizer_assigns_expected_tiers():
    prioritizer = ContactPrioritizer(Homunculus())

    contacts = [
        make_contact(body_part_id=10, force_normal=5.0, timestamp_us=1_000_000, rendering_tier=1),
        make_contact(body_part_id=3, force_normal=9.0, timestamp_us=1_000_000, rendering_tier=2),
        make_contact(body_part_id=999, force_normal=2.0, timestamp_us=1_000_000, rendering_tier=3),
    ]

    prioritized = prioritizer.prioritize(contacts, timestamp=1.0)

    by_id = {p.contact.patch.body_part_id: p for p in prioritized}
    assert by_id[10].processing_tier == 1
    assert by_id[3].processing_tier == 2
    assert by_id[999].processing_tier == 3
    assert by_id[10].priority_score > by_id[999].priority_score


def test_contact_prioritizer_recency_bonus_and_cleanup():
    prioritizer = ContactPrioritizer(Homunculus())
    contact = make_contact(body_part_id=10, force_normal=3.0, timestamp_us=1_000_000)

    first = prioritizer.prioritize([contact], timestamp=1.0)[0]
    second = prioritizer.prioritize([contact], timestamp=1.01)[0]

    assert first.priority_score > second.priority_score

    prioritizer.prioritize([], timestamp=1.2)
    assert 10 not in prioritizer.active_contacts


def test_batched_renderer_preserves_metadata_and_gating():
    model = NeuralRenderer_v2(input_dim=14)
    renderer = BatchedNeuralRenderer(model=model, max_batch_size=8)
    prioritizer = ContactPrioritizer(Homunculus())

    contacts = prioritizer.prioritize(
        [
            make_contact(body_part_id=10, force_normal=3.0, timestamp_us=1_000_000, cue_mask=FilteredContact.CUE_IMPACT),
            make_contact(body_part_id=3, force_normal=8.0, timestamp_us=1_001_000, cue_mask=FilteredContact.CUE_ALL),
        ],
        timestamp=1.0,
    )

    results = renderer.infer_batch(contacts)

    assert set(results.keys()) == {10, 3}
    assert results[10].body_part_id == 10
    assert results[3].timestamp_us == 1_001_000
    assert results[10].texture_depth == 0.0
    assert results[10].pressure_magnitude == 0.0


def test_scalable_renderer_routes_three_tiers():
    model = NeuralRenderer_v2(input_dim=14)
    renderer = ScalableNeuralRenderer(model=model, homunculus=Homunculus())

    contacts = [
        make_contact(body_part_id=10, force_normal=5.0, timestamp_us=1_000_000, rendering_tier=1),
        make_contact(body_part_id=3, force_normal=9.0, timestamp_us=1_000_000, rendering_tier=2),
        make_contact(
            body_part_id=999,
            force_normal=2.0,
            timestamp_us=1_000_000,
            rendering_tier=3,
            cue_mask=FilteredContact.CUE_IMPACT | FilteredContact.CUE_WEIGHT,
        ),
    ]

    results = renderer.render(contacts, timestamp=1.0)

    assert set(results.keys()) == {10, 3, 999}
    assert results[10].impact_trigger is True
    assert results[999].resonance_intensity == 0.0
    assert results[999].texture_depth == 0.0


def test_scalable_renderer_reset_clears_state():
    model = NeuralRenderer_v2(input_dim=14)
    renderer = ScalableNeuralRenderer(model=model, homunculus=Homunculus())

    renderer.render([make_contact(body_part_id=10, force_normal=5.0, timestamp_us=1_000_000)], timestamp=1.0)
    stats_before = renderer.get_statistics()
    assert stats_before["active_contacts"] == 1
    assert stats_before["onset_states"] == 1

    renderer.reset()

    stats_after = renderer.get_statistics()
    assert stats_after["active_contacts"] == 0
    assert stats_after["onset_states"] == 0
