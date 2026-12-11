"""Compact dashboard for doubt solving and chapter-based practice."""

from __future__ import annotations

from typing import Any, Mapping

from learning.service import GeniePlatform, QUICK_ACTIONS
from ui.components import (
    bar,
    chip_line,
    esc,
    pct,
    table,
)

__all__ = [
    "build",
    "quick_action_plan",
    "wire",
    "actions_md",
    "dashboard_markdown",
    "stats_md",
    "subject_cards_md",
]

#: refs keys each quick action pre-configures, in the order its values are fed.
_ACTION_TARGETS: dict[str, tuple[str, ...]] = {
    "ask_doubt": ("ask_mode", "ask_message"),
    "practice_mcqs": ("practice_scope",),
    "quick_revision": ("ask_mode", "ask_message"),
    "mock_test": ("practice_scope",),
}


def action_by_key(key: str) -> dict[str, str]:
    """One shipped quick action by key."""
    for action in QUICK_ACTIONS:
        if action["key"] == key:
            return dict(action)
    raise KeyError(f"Unknown quick action '{key}'. Known: {[a['key'] for a in QUICK_ACTIONS]}")


def quick_action_plan(platform: GeniePlatform, key: str) -> dict[str, Any]:
    """What a shortcut does: where it lands, what it configures, what it says."""
    action = action_by_key(key)
    stats = platform.progress.stats()
    catalog = platform.catalog()
    lines = [
        f"### {action['emoji']} {action['label']}",
        "",
        action["hint"],
        "",
        f"**Opens:** the _{action['tab'].replace('-', ' ').title()}_ module",
    ]
    if action["selector"] == "mode":
        from utils.constants import AnswerMode

        mode = AnswerMode.coerce(action["value"], default=platform.settings.answer_mode)
        lines.append(f"**Answer mode set to:** {mode.emoji} {mode.label}")
    elif action["selector"] == "scope":
        from utils.constants import TestScope

        scope = TestScope.coerce(action["value"])
        lines.append(f"**Test scope set to:** {scope.emoji} {scope.label}")
    if action["seed"]:
        lines.append(f"**Question drafted:** _{action['seed']}_")
    if catalog.is_empty:
        lines.append(
            "\n**Note:** your study library is still being prepared. You can explore "
            "your Dashboard and Progress while it is made ready."
        )
    if stats["tests"] and action["selector"] == "scope":
        weak = platform.progress.weak_areas(limit=3)
        if weak:
            lines.append(
                "\n**Weakest topics so far:** " + chip_line(area.name for area in weak)
            )
    lines.append("\nSwitch to the tab and press Enter / Generate.")
    return {
        "action": action,
        "markdown": "\n".join(lines),
        "tab": action["tab"],
        "selector": action["selector"],
        "value": action["value"],
        "seed": action["seed"],
    }


def stats_md(stats: Mapping[str, Any]) -> str:
    """Quick statistics block."""
    return table(
        ("Tests", "Questions", "Correct", "Accuracy", "Marks", "Streak", "Doubts", "Sheets"),
        [
            (
                stats.get("tests", 0),
                stats.get("questions", 0),
                stats.get("correct", 0),
                f"{bar(stats.get('accuracy', 0.0), width=8)} {pct(stats.get('accuracy', 0.0))}",
                f"{stats.get('score', 0):g}/{stats.get('max_score', 0):g}",
                f"{stats.get('streak_days', 0)} day(s)",
                stats.get("doubts", 0),
                stats.get("revision_sheets", 0),
            )
        ],
    )


def subject_cards_md(cards: list[Mapping[str, Any]]) -> str:
    """Physics, Chemistry and Biology progress in student language."""
    return table(
        ("Subject", "Progress", "Practice", "Current focus"),
        [
            (
                f"{card['emoji']} **{card['label']} Progress**",
                (
                    f"{bar(card['accuracy'], width=8)} {card['accuracy_percent']}% accuracy"
                    if card["questions"]
                    else "Ready to begin"
                ),
                f"{card['questions']} questions · {card['tests']} test(s)",
                chip_line(card["weak_topics"], empty="Take a practice test"),
            )
            for card in cards
        ],
    )


def mock_stats_md(stats: Mapping[str, Any]) -> str:
    """Mock-test statistics without internal scoring or storage details."""
    return table(
        ("Mock tests", "Questions practiced", "Overall accuracy", "Marks earned"),
        [
            (
                stats.get("tests", 0),
                stats.get("questions", 0),
                f"{bar(stats.get('accuracy', 0.0), width=8)} {pct(stats.get('accuracy', 0.0))}",
                f"{stats.get('score', 0):g} / {stats.get('max_score', 0):g}",
            )
        ],
    )


def student_profile_md(store: Any, *, daily_goal: int = 20) -> str:
    """Compact profile for the Dashboard and Ask Genie sidebars."""
    stats = store.stats()
    today = store.daily_series(days=1)[0]
    completed = min(int(today["questions"]), daily_goal)
    recent = store.recent_activity(limit=1)
    activity = (
        f"{recent[0].get('title') or recent[0].get('subject') or 'Practice test'} · "
        f"{pct(recent[0].get('accuracy'))}"
        if recent
        else "No activity yet — your next study step will appear here."
    )
    return (
        "### 👋 Student Profile\n\n"
        f"**Progress:** {stats['questions']} questions · {pct(stats['accuracy'])} accuracy  \n"
        f"**Daily Goal:** {completed}/{daily_goal} questions  \n"
        f"**Study Streak:** 🔥 {stats['streak_days']} day(s)  \n"
        f"**Recent Activity:** {esc(activity)}"
    )


def recommended_topic_md(platform: GeniePlatform) -> str:
    """One clear next step, based on weak areas before catalog coverage."""
    weak = platform.progress.weak_areas(limit=1)
    if weak:
        area = weak[0]
        return (
            f"### 🎯 Recommended Next Study Topic\n\n"
            f"**Revise {esc(area.name)}** in {esc(area.subject.title())}. "
            f"Your current accuracy is {area.accuracy_percent}%. Start with Quick Revision, "
            "then try a short practice set."
        )
    chapters = platform.catalog().chapters
    if chapters:
        chapter = chapters[0]
        return (
            "### 🎯 Recommended Next Study Topic\n\n"
            f"**Start with {esc(chapter.name)}** in {esc(chapter.subject.title())}. "
            "Ask Genie for a quick explanation, then test yourself in Practice."
        )
    return (
        "### 🎯 Recommended Next Study Topic\n\n"
        "**Ask your first doubt.** Tell Genie which chapter you are studying and it will "
        "help you choose the next step."
    )


def actions_md(actions: list[Mapping[str, Any]]) -> str:
    """Human list of the shortcuts below the buttons."""
    return "\n".join(
        f"- **{action['emoji']} {action['label']}** - {action['hint']}" for action in actions
    )


def dashboard_markdown(platform: GeniePlatform) -> str:
    """The complete student dashboard as one document (used by tests and CLI)."""
    payload = platform.dashboard()
    stats = payload["stats"]
    weak = platform.progress.weak_areas(limit=3)
    weak_topics = chip_line((area.name for area in weak), empty="No weak topics yet")
    return "\n\n".join(
        [
            "## Your NEET progress",
            table(
                ("Questions Asked", "Practice Attempts", "Accuracy", "Weak Topics"),
                [(stats["doubts"], stats["tests"], pct(stats["accuracy"]), weak_topics)],
            ),
            "Use **Ask Genie** to resolve a doubt or **Practice** to work through "
            "chapter-based PYQ-style questions.",
        ]
    )


# ---------------------------------------------------------------------------
# Gradio layout
# ---------------------------------------------------------------------------
def build(gr: Any, platform: GeniePlatform, nav: Any | None = None) -> dict[str, Any]:
    """Create the focused dashboard and its two primary shortcuts."""
    payload = platform.dashboard()
    stats = payload["stats"]
    weak_areas = platform.progress.weak_areas(limit=5)

    with gr.Column(elem_classes=["genie-hero"]):
        gr.Markdown("## Doubt solving and PYQ-based practice")
        gr.Markdown("Resolve a concept with Genie, then practise by subject and chapter.")
    with gr.Row(elem_classes=["genie-dashboard-actions"]):
        action_cards: dict[str, Any] = {}
        for key, title in (
            ("ask-genie", "💬 Ask Genie"),
            ("practice", "🎯 Start PYQ Practice"),
        ):
            with gr.Column(elem_classes=["genie-action-card"]):
                action_cards[key] = gr.Button(title, variant="primary")

    stats_widget = gr.Markdown(
        "### Your progress\n\n" + table(
            ("Questions Asked", "Practice Attempts", "Accuracy", "Weak Topics"),
            [
                (
                    stats["doubts"],
                    stats["tests"],
                    pct(stats["accuracy"]),
                    chip_line(
                        (area.name for area in weak_areas),
                        empty="No weak topics yet",
                    ),
                )
            ],
        ),
        elem_classes=["genie-main-card"],
    )
    refresh_btn = gr.Button("Refresh dashboard", size="sm")
    return {
        "stats": stats_widget,
        "buttons": action_cards,
        "refresh": refresh_btn,
        "nav": nav,
    }


def wire(
    platform: GeniePlatform,
    nav: Any,
    dashboard_refs: Mapping[str, Any],
) -> None:
    """Route the two Dashboard shortcuts to the primary student journeys."""
    for destination, button in dashboard_refs["buttons"].items():
        button.click(
            lambda selected=destination: nav.tail(selected),
            inputs=None,
            outputs=nav.outputs,
            queue=False,
        )

    def refresh() -> list[Any]:
        payload = platform.dashboard()
        weak = platform.progress.weak_areas(limit=5)
        current_stats = payload["stats"]
        return [
            "### Your progress\n\n" + table(
                ("Questions Asked", "Practice Attempts", "Accuracy", "Weak Topics"),
                [
                    (
                        current_stats["doubts"],
                        current_stats["tests"],
                        pct(current_stats["accuracy"]),
                        chip_line(
                            (area.name for area in weak),
                            empty="No weak topics yet",
                        ),
                    )
                ],
            )
        ]

    dashboard_refs["refresh"].click(
        refresh,
        inputs=None,
        outputs=[dashboard_refs["stats"]],
        queue=False,
    )
