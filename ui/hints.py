from __future__ import annotations


HINTS: dict[str, str] = {
    "llm_prompt_pass": "Uses the local text model to turn the scene blurb into a richer image prompt.",
    "lock_vignette": "Locked vignettes are skipped by background regeneration and keep their current image.",
    "scene_blurb": "This is natural prose for the writer. Edit it freely; Napkin Art translates it back into an image prompt on regeneration.",
    "lora_registry": "Project LoRA metadata and strength live here. Strength is passed directly to the image backend; weight files stay local and are matched by SHA256.",
    "bible_analyze": "Reads the manuscript with the local text model and fills world, character, and location cards.",
    "manuscript_save": "Replaces the current manuscript text and resets this chapter's vignettes to pending.",
}


def hint_text(hint_id: str) -> str:
    return HINTS.get(hint_id, "")
