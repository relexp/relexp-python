"""Tests for ``implem.walk.start_state_supplier_walk.StartStateSupplierWalk``.

Java reference: chapters.ch5.implem.walk.StartStateSupplierWalk
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\implem\\walk\\StartStateSupplierWalk.java)

No Java test exists; added per this agent's spec ("episode reset" /
"state transitions"). Java:

    getStartState() = StateWalk.of(RandUtil.getRandomIntNumber(
        min(NON_TERMINAL_POSITIONS), max(NON_TERMINAL_POSITIONS)))

``RandUtil.getRandomIntNumber(min, max)`` samples the HALF-OPEN range
``[min, max)`` (confirmed in ch5-analysis.md section 2/10 by reading
``RandUtil.java`` directly: ``(int)((Math.random()*(max-min))+min)``).
``NON_TERMINAL_POSITIONS = [2,3,4]``, so ``min=2, max=4`` -- meaning this
call is ``[2, 4)`` = only ``{2, 3}``, NEVER 4, even though
``NON_TERMINAL_POSITIONS`` lists three positions. This is a real,
documented Java quirk (x=4 is reachable via transitions from x=3 during
an episode, and does get its value updated/tested -- see
test_policy_evaluation_walk.py -- but is never itself a START state) --
preserved here exactly, matching this codebase's established
"``random.randrange(min, max)``, not ``random.randint(min, max)``"
translation convention for this exact Java idiom (per ch5-analysis.md
section 10, "translate ... to match Java's exclusive-upper-bound
semantics exactly").
"""
from src.chapters.ch5.implem.walk.start_state_supplier_walk import (
    StartStateSupplierWalk,
)
from src.chapters.ch5.implem.walk.state_walk import StateWalk


def test_environment_name():
    supplier = StartStateSupplierWalk.create()
    assert supplier.environment_name() == "walk"


def test_start_state_is_always_2_or_3_never_4():
    """Pins Java's exclusive-upper-bound RandUtil.getRandomIntNumber(2,4)
    quirk: x=4, despite being listed in NON_TERMINAL_POSITIONS, must
    never be drawn as a start state."""
    supplier = StartStateSupplierWalk.create()
    draws = {supplier.get_start_state() for _ in range(200)}
    assert draws == {StateWalk.of(2), StateWalk.of(3)}


def test_both_2_and_3_are_reachable_start_states():
    supplier = StartStateSupplierWalk.create()
    draws = [supplier.get_start_state() for _ in range(200)]
    assert StateWalk.of(2) in draws
    assert StateWalk.of(3) in draws
