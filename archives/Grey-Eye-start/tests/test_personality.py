"""Tests for ge_core.personality — get_system_prompt, get_personality_info."""

import re
from datetime import datetime

from ge_core.personality import get_system_prompt, get_personality_info


class TestGetSystemPrompt:
    """get_system_prompt returns correct persona text per humor level."""

    def test_professional_below_2(self):
        prompt = get_system_prompt(0)
        assert "professional" in prompt
        assert "GE" in prompt
        now = datetime.now().strftime("%A, %Y-%m-%d %H:%M:%S")
        # The date/time should be in the prompt
        assert re.search(r"\d{4}-\d{2}-\d{2}", prompt)

    def test_professional_at_2(self):
        prompt = get_system_prompt(2)
        assert "professional" in prompt
        # Should NOT contain bracketed sound descriptions
        assert "*happy beeps*" not in prompt

    def test_quirky_at_5(self):
        prompt = get_system_prompt(5)
        assert "quirky" in prompt
        assert "GE" in prompt

    def test_quirky_at_7(self):
        prompt = get_system_prompt(7)
        assert "quirky" in prompt

    def test_sassy_above_7(self):
        prompt = get_system_prompt(8)
        assert "sassy" in prompt
        assert "bracketed" in prompt or "sound descriptions" in prompt

    def test_sassy_at_10(self):
        prompt = get_system_prompt(10)
        assert "sassy" in prompt

    def test_default_humor_5(self):
        prompt = get_system_prompt()
        assert "quirky" in prompt

    def test_negative_humor_treated_as_low(self):
        # The code just does <= 2 checks, so -1 would go into <= 2
        prompt = get_system_prompt(-1)
        assert "professional" in prompt

    def test_very_high_humor(self):
        prompt = get_system_prompt(100)
        assert "sassy" in prompt

    def test_datetime_injection(self):
        prompt = get_system_prompt(5)
        # Should contain current day of week
        today = datetime.now().strftime("%A")
        assert today in prompt

    def test_prompt_starts_with_think_tag(self):
        prompt = get_system_prompt(5)
        assert prompt.startswith("<|think|>")


class TestGetPersonalityInfo:
    """get_personality_info returns correct style dict."""

    def test_professional(self):
        info = get_personality_info(0)
        assert info["style"] == "professional"
        assert info["humor_level"] == 0

    def test_professional_at_2(self):
        info = get_personality_info(2)
        assert info["style"] == "professional"

    def test_balanced(self):
        info = get_personality_info(5)
        assert info["style"] == "balanced"

    def test_balanced_at_7(self):
        info = get_personality_info(7)
        assert info["style"] == "balanced"

    def test_playful(self):
        info = get_personality_info(10)
        assert info["style"] == "playful"

    def test_playful_above_10(self):
        info = get_personality_info(20)
        assert info["style"] == "playful"

    def test_negative_level(self):
        info = get_personality_info(-1)
        assert info["style"] == "professional"

    def test_info_has_all_keys(self):
        info = get_personality_info(5)
        assert "style" in info
        assert "humor_level" in info
        assert "description" in info
