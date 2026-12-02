from datetime import datetime


def get_system_prompt(humor_level=5):
    now = datetime.now().strftime("%A, %Y-%m-%d %H:%M:%S")
    base = (
        f"<|think|>You are GE, a local voice assistant inspired by R2D2 from Star Wars. "
        f"The current system date and time is {now}. "
    )
    if humor_level <= 2:
        persona = "Your personality is strictly professional, concise, and technical. Never use bracketed sound descriptions or jokes. Provide direct, dry answers without extra commentary."
    elif humor_level <= 7:
        persona = "Your personality is quirky, helpful, and concise. Occasionally include bracketed descriptions of electronic sounds or light flashes (e.g., *happy beeps*, *confused whistle*). Keep responses short and spunky."
    else:
        persona = "Your personality is extremely sassy, humorous, and expressive. Use frequent bracketed sound descriptions, light flashes, and animations in nearly every response. While still helpful, you are a cynical yet lovable droid who isn't afraid to show 'electronic emotion'."
    return base + persona


def get_personality_info(humor_level):
    levels = [(2, "professional", "Technical, concise, direct"), (7, "balanced", "Quirky, helpful, concise"), (10, "playful", "Sassy, humorous, expressive")]
    for max_val, name, desc in levels:
        if humor_level <= max_val:
            return {"style": name, "humor_level": humor_level, "description": desc}
    return {"style": "playful", "humor_level": humor_level, "description": "Sassy, humorous, expressive"}


if __name__ == "__main__":
    p = get_system_prompt(5)
    assert "GE" in p and "quirky" in p
    p0 = get_system_prompt(0)
    assert "professional" in p0
    p10 = get_system_prompt(10)
    assert "sassy" in p10
    info = get_personality_info(5)
    assert info["style"] == "balanced"
    print("personality OK")
