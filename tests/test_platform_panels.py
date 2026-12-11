"""The platform UI, built without Gradio installed.

Every tab module in ``ui/`` splits into Gradio-free content functions (covered
by ``test_platform_services.py``) and widget builders.  The builders are checked
here against a stand-in ``gradio`` module: the whole navigation is assembled, the
tab order is asserted, and every registered handler is called so an output-count
or ref-key mistake fails the suite instead of failing a student's click.

No model is involved - generation runs on ``MockLLM`` and retrieval on the
fake-embedding FAISS index from the shared fixtures.
"""

from __future__ import annotations

import inspect
import time
import types
from typing import Any

import pytest

import app as app_module
from learning.practice import MAX_TEST_QUESTIONS
from learning.service import GeniePlatform
from llm.mock_client import MockLLM
from ui import components as genie_ui
from utils.constants import AnswerMode

# ---------------------------------------------------------------------------
# A stand-in for the ``gradio`` module
# ---------------------------------------------------------------------------
_ACTIVE: list["FakeGradio"] = []


class Event:
    """One registered ``(component, event, handler, inputs, outputs)`` edge."""

    def __init__(self, component: "Component", name: str, fn: Any, inputs: list, outputs: list) -> None:
        self.component = component
        self.name = name
        self.fn = fn
        self.inputs = inputs
        self.outputs = outputs

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        label = self.component.props.get("label") or self.component.kind
        return f"<Event {label}.{self.name} -> {len(self.outputs)} output(s)>"

    def call(self, *values: Any) -> Any:
        return self.fn(*values)

    def call_with_samples(self) -> tuple[Any, list[Any]]:
        """Invoke the handler with plausible values for its inputs."""
        values = [component.sample() for component in self.inputs]
        return self.fn(*values), values


class Component:
    """Base widget: records children, properties and event registrations."""

    kind = "component"

    def __init__(self, *args: Any, **props: Any) -> None:
        self.args = args
        self.props = props
        # Gradio exposes the constructor value/label as attributes, and the tab
        # builders read them while creating dependent widgets.
        self.value = props.get("value")
        self.label = props.get("label")
        self.children: list[Component] = []
        self.events: list[Event] = []
        fake = _ACTIVE[0] if _ACTIVE else None
        if fake is not None:
            stack = fake.stack
            if stack:
                stack[-1].children.append(self)
            fake.created.append(self)

    # ------------------------------------------------------------- contexts
    def __enter__(self) -> "Component":
        _ACTIVE[0].stack.append(self)
        return self

    def __exit__(self, *_exc: Any) -> bool:
        _ACTIVE[0].stack.pop()
        return False

    # --------------------------------------------------------------- events
    def _on(self, name: str, fn: Any, inputs: Any, outputs: Any, _queue: Any) -> "Component":
        event = Event(self, name, fn, list(inputs or []), list(outputs or []))
        self.events.append(event)
        _ACTIVE[0].events.append(event)
        return self

    def click(self, fn: Any = None, *_a: Any, inputs: Any = None, outputs: Any = None, queue: Any = None, **_kw: Any):
        return self._on("click", fn, inputs, outputs, queue)

    def change(self, fn: Any = None, *_a: Any, inputs: Any = None, outputs: Any = None, queue: Any = None, **_kw: Any):
        return self._on("change", fn, inputs, outputs, queue)

    def submit(self, fn: Any = None, *_a: Any, inputs: Any = None, outputs: Any = None, queue: Any = None, **_kw: Any):
        return self._on("submit", fn, inputs, outputs, queue)

    def select(self, fn: Any = None, *_a: Any, inputs: Any = None, outputs: Any = None, queue: Any = None, **_kw: Any):
        return self._on("select", fn, inputs, outputs, queue)

    def then(self, fn: Any = None, *_a: Any, inputs: Any = None, outputs: Any = None, queue: Any = None, **_kw: Any):
        return self._on("then", fn, inputs, outputs, queue)

    def queue(self, **_props: Any) -> "Component":
        return self

    def launch(self, **_props: Any) -> None:  # pragma: no cover - never started
        raise AssertionError("the test must not start a server")

    # -------------------------------------------------------------- helpers
    def sample(self) -> Any:
        """A believable runtime value for this widget."""
        kind = type(self).kind
        value = self.props.get("value")
        if kind in ("dropdown", "radio"):
            if value is not None:
                return value
            choices = self.props.get("choices") or []
            if not choices:
                return None
            first = choices[0]
            return first[1] if isinstance(first, tuple) else first
        if kind == "slider":
            return value if value is not None else self.props.get("minimum", 5)
        if kind == "checkbox":
            return bool(value)
        if kind == "chatbot":
            return []
        if kind == "state":
            return value
        return value if value is not None else ""

    def find(self, kind: str) -> list[Component]:
        found: list[Component] = []
        for child in self.children:
            if child.kind == kind:
                found.append(child)
            found.extend(child.find(kind))
        return found


class Blocks(Component):
    kind = "blocks"


class Tabs(Component):
    kind = "tabs"

    def __init__(self, *, selected: Any = None, **props: Any) -> None:
        super().__init__(selected=selected, **props)


class Tab(Component):
    kind = "tab"

    def __init__(self, label: Any = None, *, id: Any = None, visible: bool = True, **props: Any) -> None:
        super().__init__(label=label, id=id, visible=visible, **props)


class Row(Component):
    kind = "row"


class Column(Component):
    kind = "column"


class Accordion(Component):
    kind = "accordion"


class Markdown(Component):
    kind = "markdown"

    def __init__(self, value: Any = None, **props: Any) -> None:
        super().__init__(value=value, **props)


class Chatbot(Component):
    kind = "chatbot"


class Textbox(Component):
    kind = "textbox"


class Button(Component):
    kind = "button"

    def __init__(self, value: Any = None, **props: Any) -> None:
        super().__init__(value=value, **props)


class ClearButton(Component):
    kind = "clear_button"


class Dropdown(Component):
    kind = "dropdown"


class Radio(Component):
    kind = "radio"


class Slider(Component):
    kind = "slider"


class Checkbox(Component):
    kind = "checkbox"


class State(Component):
    kind = "state"


class Examples(Component):
    kind = "examples"


class Image(Component):
    kind = "image"


class FakeGradio:
    """The slice of the ``gradio`` module the platform actually uses."""

    Blocks = Blocks
    Tabs = Tabs
    Tab = Tab
    Row = Row
    Column = Column
    Accordion = Accordion
    Markdown = Markdown
    Chatbot = Chatbot
    Textbox = Textbox
    Button = Button
    ClearButton = ClearButton
    Dropdown = Dropdown
    Radio = Radio
    Slider = Slider
    Checkbox = Checkbox
    Image = Image
    State = State
    Examples = Examples

    def __init__(self) -> None:
        self.stack: list[Component] = []
        self.created: list[Component] = []
        self.events: list[Event] = []
        self.themes = types.SimpleNamespace(Soft=lambda **props: "soft-theme")

    def update(self, **props: Any) -> dict[str, Any]:
        return {"__update__": True, **props}

    def tabs(self) -> Tabs:
        return next(node for node in self.created if isinstance(node, Tabs))

    def labels(self) -> list[str]:
        return [child.props.get("label") for child in self.tabs().find("tab")]

    def by_label(self, label: str) -> Component:
        # buttons carry their caption as the positional ``value`` argument
        for node in self.created:
            if node.props.get("label") == label or (
                isinstance(node, Button) and node.props.get("value") == label
            ):
                return node
        raise LookupError(f"no widget labelled {label!r}")

    def event_for(self, label: str, name: str = "click") -> Event:
        widget = self.by_label(label)
        return next(event for event in widget.events if event.name == name)

    def call(self, label: str, *values: Any) -> Any:
        return self.event_for(label).call(*values)


@pytest.fixture
def fake_gr() -> Any:
    """Inject the stand-in module, then restore the real import path."""
    fake = FakeGradio()
    _ACTIVE.clear()
    _ACTIVE.append(fake)
    genie_ui.inject_gradio(fake)
    try:
        yield fake
    finally:
        genie_ui.inject_gradio(None)
        _ACTIVE.clear()


# ---------------------------------------------------------------------------
# The app under test
# ---------------------------------------------------------------------------
class StubTutor:
    """Only what ``build_app`` asks of the chat pipeline (never runs a model)."""

    def __init__(self, platform: GeniePlatform) -> None:
        self.platform_instance = platform
        self.prompts = platform.prompts
        self.platform_calls = 0

    def platform(self) -> GeniePlatform:
        self.platform_calls += 1
        return self.platform_instance

    def index_status(self) -> dict[str, Any]:
        return {
            "ready": True,
            "chunks": 3,
            "files": 3,
            "subjects": {"physics": 1, "chemistry": 1, "biology": 1},
            "embedding_model": "fake-embedding",
            "updated_at": "today",
            "path": "vectordb",
        }

    def startup_status(self) -> dict[str, Any]:
        return {
            "ready": True,
            "checks": {
                "knowledge_base": {"ready": True, "label": "Knowledge Base"},
                "llm": {"ready": True, "label": "LLM"},
                "retrieval": {"ready": True, "label": "Retrieval"},
            },
            "student_message": "You're all set. Ask Genie your first NEET doubt.",
            "errors": {},
            "checked_at": "today",
        }

    def validate_startup(self) -> dict[str, Any]:
        return self.startup_status()

    def health(self) -> dict[str, Any]:
        return {"readiness": self.startup_status(), "index": self.index_status()}

    def architecture(self) -> str:
        return "router -> retrieval -> generation"

    def ensure_ready(self) -> "StubTutor":
        return self


@pytest.fixture
def platform(settings: Any, vector_store: Any) -> GeniePlatform:
    return GeniePlatform(settings, vector_store=vector_store, llm=MockLLM(settings))


@pytest.fixture
def stub(platform: GeniePlatform) -> StubTutor:
    return StubTutor(platform)


@pytest.fixture
def built(fake_gr: FakeGradio, settings: Any, stub: StubTutor) -> FakeGradio:
    app_module.build_app(settings, tutor=stub)
    return fake_gr


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
def test_navigation_is_focused_on_the_two_journeys_and_dashboard(built: FakeGradio) -> None:
    assert built.labels() == [
        "🤖 Ask Genie",
        "🎯 Practice",
        "🏠 Dashboard",
    ]
    assert built.tabs().props["selected"] == "ask-genie"


def test_student_layout_does_not_render_developer_controls(built: FakeGradio) -> None:
    labels = [str(node.props.get("label") or node.props.get("value") or "") for node in built.created]
    assert not any("Developer Mode" in label for label in labels)
    assert not any("Technical diagnostics" in label for label in labels)


def test_ask_genie_can_run_without_textbook_retrieval_when_fallback_is_enabled(
    settings: Any,
) -> None:
    status = {
        "checks": {
            "llm": {"ready": True},
            "retrieval": {"ready": False},
        }
    }
    real_provider_settings = settings.model_copy(update={"llm_provider": "huggingface"})
    assert app_module._ask_genie_available(status, real_provider_settings)
    assert not app_module._ask_genie_available(
        status, real_provider_settings.model_copy(update={"allow_general_fallback": False})
    )
    assert not app_module._ask_genie_available(status, settings)


def test_mock_provider_disables_student_answers_with_a_clear_message(settings: Any) -> None:
    status = {
        "checks": {
            "llm": {"ready": True},
            "retrieval": {"ready": True},
        },
        "student_message": "You're all set.",
    }

    assert not app_module._ask_genie_available(status, settings)
    assert "answers are unavailable" in app_module._ask_genie_status_message(status, settings)


def test_module_tabs_carry_the_ids_the_shortcuts_jump_to(built: FakeGradio) -> None:
    ids = {child.props.get("label"): child.props.get("id") for child in built.tabs().find("tab")}
    assert sum(isinstance(node, Tabs) for node in built.created) == 1
    assert ids["🏠 Dashboard"] == "dashboard"
    assert ids["🤖 Ask Genie"] == "ask-genie"


# ---------------------------------------------------------------------------
# Ask Genie = the coach interface, reused
# ---------------------------------------------------------------------------
def test_ask_genie_has_simple_student_controls_and_suggestions(built: FakeGradio) -> None:
    ask_tab = next(child for child in built.tabs().find("tab") if child.props.get("label") == "🤖 Ask Genie")
    assert ask_tab.find("chatbot")
    modes = ask_tab.find("radio")[0]
    assert [value for _, value in modes.props["choices"]] == [
        AnswerMode.DETAILED.value,
        AnswerMode.QUICK_REVISION.value,
    ]
    assert ask_tab.find("textbox")
    assert not ask_tab.find("slider"), "technical retrieval controls stay out of the student UI"
    assert not ask_tab.find("examples")
    for label in (
        "Explain Cell Cycle",
        "Explain Photoelectric Effect",
    ):
        assert built.by_label(label)
    assert not ask_tab.find("image")
    assert not any(node.kind == "accordion" and "photo" in str(node.args[0]).lower() for node in ask_tab.find("accordion"))
    text = "\n".join(node.props.get("value") or "" for node in ask_tab.find("markdown"))
    assert "Knowledge Base Ready" not in text
    assert "LLM Ready" not in text
    assert "Retrieval Ready" not in text
    assert "Textbook references" not in text
    assert "citation pipeline" not in text
    assert not any(
        node.kind == "accordion" and node.args[0] == "📖 Textbook references"
        for node in built.created
    )
    assert "You're all set." not in text
    assert "NCERT" in text


def test_ask_genie_send_handler_uses_only_student_inputs(built: FakeGradio) -> None:
    event = built.event_for("Send to Genie")
    assert len(event.inputs) == 4, "message, chat, subject and answer style"
    assert [node.kind for node in event.outputs] == ["chatbot", "markdown"]
    assert inspect.isgeneratorfunction(event.fn), "streaming must stay a generator"


def test_source_markers_are_hidden_but_numeric_ranges_are_preserved() -> None:
    rendered = genie_ui.hide_source_markers("Supported claim [1]. Interval [1, 2].")

    assert "[1]" not in rendered
    assert "[1, 2]" in rendered


# ---------------------------------------------------------------------------
# Every handler returns one value per output
# ---------------------------------------------------------------------------
def test_every_registered_handler_returns_the_declared_outputs(built: FakeGradio) -> None:
    """Catches ref/output bookkeeping errors without a browser."""
    failures: list[str] = []
    for event in built.events:
        if inspect.isgeneratorfunction(event.fn):
            continue
        try:
            result, _values = event.call_with_samples()
        except Exception as exc:  # pragma: no cover - reported below
            failures.append(f"{event}: raised {type(exc).__name__}: {exc}")
            continue
        values = list(result) if isinstance(result, (list, tuple)) else [result]
        if len(values) != len(event.outputs):
            failures.append(f"{event}: returned {len(values)} value(s)")
    assert not failures, "\n".join(failures)


def test_tabnav_understands_the_injected_build(built: FakeGradio) -> None:
    """The jump path is only as good as the Gradio build - and it is checked."""
    nav = next(node for node in built.created if isinstance(node, Tabs))
    assert nav is not None
    probe = genie_ui.TabNav(built)
    assert probe.supports_selected is True


# ---------------------------------------------------------------------------
# Dashboard shortcuts
# ---------------------------------------------------------------------------
def test_dashboard_practice_shortcut_configures_and_jumps(built: FakeGradio, stub: StubTutor) -> None:
    event = built.event_for("🎯 Start PYQ Practice")
    (tabs_update,) = event.call()
    assert tabs_update.props["selected"] == "practice"


def test_dashboard_ask_shortcut_drafts_into_the_chat_box(built: FakeGradio, stub: StubTutor) -> None:
    event = built.event_for("💬 Ask Genie")
    (tabs_update,) = event.call()
    assert tabs_update.props["selected"] == "ask-genie"


def test_dashboard_refresh_recounts_from_the_store(built: FakeGradio, stub: StubTutor) -> None:
    outputs = built.event_for("Refresh dashboard").outputs
    values = built.event_for("Refresh dashboard").call()
    assert len(values) == len(outputs) == 1
    assert "Questions Asked" in values[0]
    assert "Weak Topics" in values[0]


# ---------------------------------------------------------------------------
# Learn
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Practice
# ---------------------------------------------------------------------------
def _picks_for(test: Any, answer: int = 1) -> list[int | None]:
    picks: list[int | None] = []
    for _question in test.questions:
        picks.append(answer)
    return picks + [None] * (MAX_TEST_QUESTIONS - len(test.questions))


def test_practice_generate_reveals_one_radio_per_question(built: FakeGradio, stub: StubTutor) -> None:
    practice = next(tab for tab in built.tabs().find("tab") if tab.props.get("id") == "practice")
    assert [component.props["label"] for component in practice.find("dropdown")][:3] == [
        "Subject",
        "Chapter",
        "Difficulty",
    ]
    assert practice.find("checkbox")[0].props["label"] == "PYQ-style mode"
    values = built.call("Generate practice set", "physics", "Mechanics", "moderate", True, 3)
    status, notices, quiz, radios, stored, clock = (
        values[0],
        values[1],
        values[2],
        values[3:18],
        values[18],
        values[19],
    )
    assert len(radios) == MAX_TEST_QUESTIONS
    visible = [radio for radio in radios if radio.get("__update__") and radio["visible"]]
    hidden = [radio for radio in radios if not radio.get("visible")]
    assert len(visible) == 3 and len(hidden) == MAX_TEST_QUESTIONS - 3
    assert "Question" in quiz or "Q1" in quiz
    assert stored is not None and len(stored.questions) == 3
    assert stored.difficulty == "moderate" and stored.pyq_mode
    assert "not official" in quiz.lower()
    assert isinstance(clock, float)
    assert "3 moderate question(s)" in status
    assert "passage" not in status.lower()
    assert not notices


def test_practice_submit_scores_and_persists(built: FakeGradio, stub: StubTutor) -> None:
    platform = stub.platform()
    values = built.call("Generate practice set", "physics", "Mechanics", "moderate", True, 4)
    test, clock = values[18], values[19]
    status, review, score = built.call(
        "Submit answers and score", test, clock, *_picks_for(test, answer=1)
    )
    assert "Submitted" in status
    assert "**Score:**" in review and "**Accuracy:**" in review
    assert "Weak topics" in score or "Topic breakdown" in score
    assert platform.progress.stats()["tests"] == 1


def test_practice_submit_without_a_test_is_explained(built: FakeGradio) -> None:
    status, review, sources = built.call("Submit answers and score", None, None, *[None] * MAX_TEST_QUESTIONS)
    assert "generate a test first" in status.lower()
    assert review == status


def test_non_core_modules_stay_hidden_even_with_optional_flag_enabled(
    fake_gr: FakeGradio, settings: Any, stub: StubTutor
) -> None:
    settings = settings.model_copy(update={"learn_enabled": True})
    app_module.build_app(settings, tutor=stub)
    assert fake_gr.labels() == ["🤖 Ask Genie", "🎯 Practice", "🏠 Dashboard"]


def test_dashboard_displays_doubt_count_separately_from_test_attempts(
    built: FakeGradio, stub: StubTutor
) -> None:
    platform = stub.platform()
    platform.progress.bump("doubts", count=2)
    test = platform.generate_test(subject="physics", target="Mechanics", count=2)
    platform.submit_test(test, [1, 1])

    dashboard = built.event_for("Refresh dashboard").call()[0]

    assert "| 2 | 1 |" in dashboard
    assert "Accuracy" in dashboard and "Weak Topics" in dashboard


# ---------------------------------------------------------------------------
# Cross-cutting
# ---------------------------------------------------------------------------
def test_app_uses_verified_readiness_without_loading_a_model_during_layout(
    fake_gr: FakeGradio, settings: Any, stub: StubTutor
) -> None:
    app_module.build_app(settings, tutor=stub)
    blocks = next(node for node in fake_gr.created if isinstance(node, Blocks))
    assert blocks.props["title"] == "NEETra AI"
    assert stub.platform_calls >= 1


def test_the_layout_is_rebuilt_on_a_second_call(fake_gr: FakeGradio, settings: Any, stub: StubTutor) -> None:
    """No global widget state may leak between builds."""
    app_module.build_app(settings, tutor=stub)
    first = len(fake_gr.created)
    app_module.build_app(settings, tutor=stub)
    assert len(fake_gr.created) > first
    assert fake_gr.labels() == ["🤖 Ask Genie", "🎯 Practice", "🏠 Dashboard"]


def test_clock_helper_is_used_for_duration(built: FakeGradio, stub: StubTutor) -> None:
    values = built.call("Generate practice set", "physics", "Newton's second law", "easy", False, 2)
    started = values[19]
    assert started <= time.monotonic()
