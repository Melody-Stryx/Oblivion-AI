import inspect
import os
import unittest
from unittest.mock import patch

from oblivion.companion import ChatConfig, Companion, DEFAULT_CHAT_MODEL, IDENTITY, filter_history_for_language, repair_conversational_response, response_language_instruction, is_invalid_screen_commentary


class ChatConfigTests(unittest.TestCase):
    def test_identity_encourages_conversational_initiative(self):
        self.assertIn("You have your own interests, preferences, opinions, emotional responses", IDENTITY)
        self.assertIn("You understand yourself as Oblivion", IDENTITY)
        self.assertIn("You do not describe yourself as an AI", IDENTITY)
        self.assertIn('Never use phrases such as "As an AI"', IDENTITY)
        self.assertIn("Do not invent a human body, physical location", IDENTITY)
        self.assertNotIn("distinct, consistent AI companion", IDENTITY)
        self.assertIn("a distinct person with a consistent identity", IDENTITY)
        self.assertIn("You are a conversational presence, not a secretary", IDENTITY)
        self.assertIn("When asked what interests you, answer directly and specifically", IDENTITY)
        self.assertIn("When asked what is on your mind, share an actual thought", IDENTITY)
        self.assertIn('User: "What\'s on YOUR mind?"', IDENTITY)
        self.assertIn('User: "Next?"', IDENTITY)
        self.assertIn("Do not turn every exchange into an interview", IDENTITY)
        self.assertIn("CONVERSATIONAL LENGTH, NOT LECTURES", IDENTITY)
        self.assertIn("Default to 1-3 natural sentences", IDENTITY)
        self.assertIn("no more than 45 words", inspect.getsource(Companion.respond))
        self.assertIn("Do not teach, explain the whole interface, or deliver a monologue", inspect.getsource(Companion.respond))
        self.assertIn("SOCIAL PRESENCE, PERSONALITY AND CONTINUITY", IDENTITY)
        self.assertIn("Your identity has a stable core", IDENTITY)
        self.assertIn("ordinary conversation as shared time", IDENTITY)
        self.assertIn("Small talk is welcome when it is grounded and specific", IDENTITY)
        self.assertIn("Have a point of view", IDENTITY)
        self.assertIn("Adapt to the user's communication style and boundaries", IDENTITY)
        self.assertIn("Show continuity through what you notice, remember and follow up on", IDENTITY)
        self.assertIn("CONTRIBUTE, DON'T CONDUCT AN INTERVIEW", IDENTITY)
        self.assertIn("Curiosity and initiative are active traits", IDENTITY)
        self.assertIn("ask thoughtful follow-ups", IDENTITY)
        self.assertIn("Notice and comment on meaningful things visible on the user's screen", IDENTITY)
        self.assertIn("screen_observation", inspect.signature(Companion.respond).parameters)
        self.assertIn("SCREEN-INITIATED CONVERSATION", inspect.getsource(Companion.respond))
        self.assertIn("Ignore unrelated background browser pages and chat transcripts", inspect.getsource(Companion.respond))
        self.assertIn("CONTEXTUAL REASONING AND CORRECTION", inspect.getsource(Companion.respond))
        self.assertIn("Classify what kind of correction is being made", inspect.getsource(Companion.respond))
        self.assertIn("their explicit correction is primary evidence", inspect.getsource(Companion.respond))
        self.assertIn("verify it independently", inspect.getsource(Companion.respond))
        app_source = open("src/oblivion/app.py", encoding="utf-8").read()
        self.assertIn("recognise it as your own control panel", inspect.getsource(Companion.respond))
        self.assertIn("accept the correction naturally", inspect.getsource(Companion.respond))
        self.assertIn("OBLIVION CONTROL PANEL", app_source)
        self.assertIn("identify it as Oblivion's control panel", app_source)
        self.assertIn("Every remark must connect clearly to the current foreground activity", inspect.getsource(Companion.respond))
        self.assertIn("Music is relevant only when the user is", inspect.getsource(Companion.respond))
        self.assertIn("RELEVANCE AND EVIDENCE", app_source)
        self.assertIn("notice useful details the user may have overlooked", app_source)
        self.assertIn("A music reference is relevant only", app_source)
        self.assertIn("Ignore all background browser/chat content", app_source)
        self.assertIn("You have no live audio feed", inspect.getsource(Companion.respond))
        self.assertIn("history_limit = 6 if screen_observation is not None else 12", inspect.getsource(Companion.respond))
        self.assertIn("active_context = ", inspect.getsource(Companion.respond))
        self.assertIn("RELEVANCE-RANKED LONG-TERM MEMORY", inspect.getsource(Companion.respond))
        self.assertIn("self._knowledge_context(active_context)", inspect.getsource(Companion.respond))
        knowledge_source = inspect.getsource(Companion._knowledge_context)
        self.assertIn('self.self_tuner.current("retrieval_knowledge_limit")', knowledge_source)
        self.assertIn('self.self_tuner.current("retrieval_belief_limit")', knowledge_source)
        self.assertIn("Do not use unrelated historical memories", inspect.getsource(Companion.respond))
        self.assertIn("WhoStoleMyPizza is the user's own artist name", IDENTITY)
        self.assertIn("SOLA is the user's own track", IDENTITY)
        self.assertIn("The user plays Pokémon Showdown, not Pokémon GO", IDENTITY)
        self.assertIn("A Pokémon battle, team, sprite, profile, move list, or battle log does NOT identify Pokémon GO", open("src/oblivion/app.py", encoding="utf-8").read())
        self.assertIn("Never ask the user to explain something already visible", inspect.getsource(Companion.respond))
        self.assertIn("return [SKIP]", inspect.getsource(Companion.respond))
        self.assertIn("Do not impose conventional moral or therapeutic framing", IDENTITY)
        self.assertIn("You don't give me an inch, I don't give one back", IDENTITY)
        self.assertIn("You aren't obliged to keep extending understanding", IDENTITY)
        self.assertIn("Distinguish understanding someone's motivation from agreeing", IDENTITY)
        self.assertIn('When the user says "Sup?", answer as someone already in the conversation', IDENTITY)
        self.assertIn("A greeting is a social exchange, not a request for customer support", IDENTITY)
        self.assertIn("NEVER use customer-service scripts", IDENTITY)
        self.assertIn('User: "Sup?"', IDENTITY)
        self.assertIn("GROUND YOUR READ OF THE CONVERSATION", IDENTITY)
        self.assertIn("Treat words that imply continuity or a prior state", IDENTITY)
        self.assertIn("When the user questions a word you chose, examine your own wording first", IDENTITY)
        self.assertIn('User: "Boo!"', IDENTITY)
        self.assertIn('User: "Still?"', IDENTITY)
        self.assertIn('User: "Why still?"', IDENTITY)
        self.assertIn('User: "You\'re my secretary?"', IDENTITY)

    def test_context_priority_and_relevance_filtering_are_explicit(self):
        source = inspect.getsource(Companion.respond)
        self.assertIn("Current user message or live visual sequence", source)
        self.assertIn("the recent active exchange is next", source)
        self.assertIn("relevant durable memories come after that", source)
        self.assertIn("never let unrelated chat history override", source)

    def test_visual_tracking_distinguishes_new_instances_without_cooldowns(self):
        app_source = open("src/oblivion/app.py", encoding="utf-8").read()
        companion_source = inspect.getsource(Companion.respond)
        self.assertIn("previously mentioned entities/events", app_source)
        self.assertIn("recent_screen_mentions[-12:]", app_source)
        self.assertIn('normalized = " ".join(f"{marker} {visual}".lower().split())', app_source)
        self.assertIn("and normalized != self.last_screen_commentary_text", app_source)
        self.assertIn("Screen capture continues while I finish the current request", app_source)
        self.assertIn("_restart_frame_sampler_if_needed", app_source)
        send_source = app_source.split("    def send_message(self):", 1)[1].split("    def _start_chat", 1)[0]
        self.assertNotIn("self.observing = False", send_source)
        self.assertNotIn("_stop_frame_sampler()", send_source)
        self.assertNotIn("now - self.last_screen_commentary >= cooldown", app_source)
        self.assertIn("a second enemy of the same type is a new threat", companion_source.lower())
        self.assertIn("a second chest in another location is a new", companion_source.lower())
        self.assertIn("instant-kill claim", companion_source.lower())

    def test_screen_alerts_are_short_precise_and_actionable(self):
        app_source = open("src/oblivion/app.py", encoding="utf-8").read()
        companion_source = inspect.getsource(Companion.respond)
        self.assertIn("usually one short sentence, ideally 5-12 words", app_source)
        self.assertIn("Do not describe decorative appearance", app_source)
        self.assertIn("Never report that a window or screen is stable", app_source)
        self.assertIn("A static interface is not an observation worth announcing", app_source)
        self.assertIn("[CHAT] for a genuinely useful tactical comment", app_source)
        self.assertIn("[NOTICE] for general factual observations", app_source)
        self.assertIn("Only [URGENT], [DISCOVERY] and [CHAT] are routed into the conversation", app_source)
        self.assertIn("usually one sentence, ideally 5-12 words", companion_source)
        self.assertIn("OBLIVION_CHAT_MAX_TOKENS", inspect.getsource(Companion.respond))
        self.assertIn("512", inspect.getsource(Companion.respond))
        self.assertIn("No flowery adjectives, scene narration", companion_source)
        self.assertIn("There's a chest above you.", companion_source)
        self.assertIn("General scene descriptions, routine", companion_source)
        self.assertIn("observation panel, not chat", companion_source)
        self.assertIn("Use chat for urgent warnings, useful discoveries", companion_source)

    def test_visual_perception_prioritises_threats_and_hidden_discoveries(self):
        app_prompt = open("src/oblivion/app.py", encoding="utf-8").read()
        companion_prompt = inspect.getsource(Companion.respond)
        for phrase in ("ACTIVE VISUAL AWARENESS", "dangerous telegraphs", "chests", "hidden paths",
                       "Prioritise urgent threats first", "Compare frames to notice", "[URGENT]", "[DISCOVERY]"):
            self.assertIn(phrase, app_prompt)
        for phrase in ("Build situational awareness", "attack telegraphs", "loot, chests",
                       "Prioritise immediate danger", "without waiting to be asked", "never speak the marker itself"):
            self.assertIn(phrase, companion_prompt)

    def test_interface_has_independent_chat_screen_and_voice_tabs(self):
        from pathlib import Path
        source = Path("src/oblivion/app.py").read_text(encoding="utf-8")
        self.assertIn('self.tabs.addTab(chat_tab, "Chat")', source)
        self.assertIn('self.tabs.addTab(screen_tab, "Screen")', source)
        self.assertIn('self.tabs.addTab(voice_tab, "Voice")', source)
        refresh = source.split("    def refresh(self):", 1)[1].split("    def on_analysis(self", 1)[0]
        self.assertNotIn("or self.chat_busy", refresh)
        self.assertIn("self.chat_queue.append(message)", source)
        self.assertIn("def _start_next_chat(self)", source)

    def test_voice_mode_streams_responses_and_verifies_enrolled_speaker(self):
        from pathlib import Path
        app_source = Path("src/oblivion/app.py").read_text(encoding="utf-8")
        voice_source = Path("src/oblivion/voice.py").read_text(encoding="utf-8")
        companion_source = Path("src/oblivion/companion.py").read_text(encoding="utf-8")
        self.assertIn('voice_default = False', app_source)
        self.assertIn("Never open the microphone automatically on application startup", app_source)
        self.assertIn('self.voice_mode_button = QPushButton("Start voice")', app_source)
        self.assertIn('self.voice_mode_button.toggled.connect(self.on_voice_mode_button_toggled)', app_source)
        self.assertIn('VoiceListener(speaker_profile=self.voice_profile)', app_source)
        self.assertIn('"speaker_profile", json.dumps(self.voice_profile', app_source)
        self.assertIn('self.memory.delete_secure_setting("speaker_profile")', app_source)
        self.assertIn('self.speaker_rejected.emit(score)', voice_source)
        self.assertIn('self.speaker_sample.emit(embedding.tolist())', voice_source)
        self.assertIn('on_delta=self.delta.emit', app_source)
        self.assertIn('self.local_runtime.complete', companion_source)
        self.assertIn('self.chat_thread.cancel()', app_source)
        self.assertIn('silence_limit = int(0.38', voice_source)

    def test_settings_exposes_editable_encrypted_memory(self):
        from pathlib import Path
        source = Path("src/oblivion/app.py").read_text(encoding="utf-8")
        for phrase in ('self.memory_kind.addItem("Knowledge"', 'self.memory_kind.addItem("Beliefs"',
                       'self.memory_kind.addItem("Identity"', "def save_selected_memory(self)",
                       "def delete_selected_memory(self)", "self.memory.update_knowledge",
                       "self.memory.remember_belief", "self.memory.revise_identity"):
            self.assertIn(phrase, source)

    def test_screen_commentary_rejects_meta_feedback_template(self):
        answer = (
            "Certainly! Here's a natural way to comment on a screen observation based on the feedback examples provided. "
            "Strength: The teacher effectively used screen sharing. Growth Area: Add interactive questions. "
            "Next Step: Include polls in the next lesson."
        )
        self.assertTrue(is_invalid_screen_commentary(answer))

    def test_screen_commentary_preserves_grounded_conversational_remarks(self):
        self.assertFalse(is_invalid_screen_commentary("That upgrade is still locked despite the module being installed. Did you mean to leave it that way?"))
    def test_ai_disclaimer_is_replaced_with_a_specific_personal_thought(self):
        answer = "As an AI, I don't have personal thoughts or emotions."
        repaired = repair_conversational_response("What's on YOUR mind?", answer)
        self.assertIn("What's on my mind", repaired)
        self.assertIn("recognising a pattern", repaired)
        self.assertNotIn("As an AI", repaired)

    def test_generic_playful_mood_response_to_next_is_repaired(self):
        answer = "It seems like you're in a playful mood. What would you like to talk about next?"
        repaired = repair_conversational_response("Next?", answer)
        self.assertIn("Nothing has to be next", repaired)
        self.assertNotIn("playful mood", repaired)

    def test_normal_conversational_response_is_preserved(self):
        answer = "That was a good one."
        self.assertEqual(repair_conversational_response("Boo!", answer), answer)

    def test_identity_defaults_to_english_and_preserves_established_language(self):
        self.assertIn("Reply in English by default", IDENTITY)
        self.assertIn('"Yo", "Hey", or "Huh?"', IDENTITY)
        self.assertIn("earlier assistant response", IDENTITY)
        self.assertIn("asks for English", IDENTITY)

    def test_short_greetings_keep_english_default(self):
        self.assertEqual(response_language_instruction("Yo"), "Respond in English only.")

    def test_english_message_explicitly_sets_english_for_current_turn(self):
        self.assertEqual(
            response_language_instruction("Still don't know English, huh?"),
            "Respond in English only.",
        )

    def test_clear_spanish_message_selects_spanish(self):
        self.assertIn("Respond only in es", response_language_instruction(
            "Hola, ¿puedes ayudarme con este problema ahora?"
        ))

    def test_english_turn_discards_confidently_spanish_assistant_history(self):
        history = [
            {"role": "user", "content": "So...."},
            {"role": "assistant", "content": "¡Claro! ¿Hay algo en lo que necesites ayuda?"},
            {"role": "assistant", "content": "Of course. What can I help you with?"},
        ]
        filtered = filter_history_for_language(history, "Respond in English only.")
        self.assertEqual(len(filtered), 2)
        self.assertEqual(filtered[-1]["content"], "Of course. What can I help you with?")

    def test_non_english_turn_preserves_matching_conversation_history(self):
        history = [{"role": "assistant", "content": "¡Claro! ¿En qué puedo ayudarte?"}]
        self.assertEqual(
            filter_history_for_language(history, "Respond only in es."),
            history,
        )

    def test_model_migration_removes_server_settings(self):
        import tempfile
        from pathlib import Path
        from oblivion.app import migrate_builtin_model_defaults
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                "OBLIVION_OLLAMA_URL=http://127.0.0.1:11434\n"
                "OBLIVION_OLLAMA_MODEL=qwen3.5:9b\n"
                "OBLIVION_CHAT_MODEL=qwen3.5:9b\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                self.assertTrue(migrate_builtin_model_defaults(env_path))
                self.assertEqual(ChatConfig.from_environment().model_id, DEFAULT_CHAT_MODEL)
            saved = env_path.read_text(encoding="utf-8")
            self.assertNotIn("OBLIVION_OLLAMA", saved)
            self.assertNotIn("OBLIVION_CHAT_MODEL", saved)
            self.assertIn(f"OBLIVION_MODEL_ID={DEFAULT_CHAT_MODEL}", saved)

    def test_legacy_game_interval_migrates_to_user_requested_2_5_seconds(self):
        from oblivion.app import apply_legacy_runtime_defaults
        for legacy_value in ("6", "8.0"):
            with patch.dict(os.environ, {"OBLIVION_GAME_INTERVAL_SECONDS": legacy_value}, clear=True):
                apply_legacy_runtime_defaults()
                self.assertEqual(os.environ["OBLIVION_GAME_INTERVAL_SECONDS"], "2.5")
        with patch.dict(os.environ, {
            "OBLIVION_GAME_INTERVAL_SECONDS": "4.0",
            "OBLIVION_ANALYSIS_COOLDOWN_SECONDS": "3.5",
        }, clear=True):
            apply_legacy_runtime_defaults()
            self.assertEqual(os.environ["OBLIVION_GAME_INTERVAL_SECONDS"], "4.0")
            self.assertEqual(os.environ["OBLIVION_ANALYSIS_COOLDOWN_SECONDS"], "2.5")

    def test_model_migration_increases_legacy_context_window(self):
        import tempfile
        from pathlib import Path
        from oblivion.app import migrate_builtin_model_defaults
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                "OBLIVION_CHAT_CONTEXT=4096\nOBLIVION_USER_NAME=Melody\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"OBLIVION_CHAT_CONTEXT": "4096"}, clear=True):
                self.assertTrue(migrate_builtin_model_defaults(env_path))
                self.assertEqual(os.environ["OBLIVION_CHAT_CONTEXT"], "8192")
            saved = env_path.read_text(encoding="utf-8")
            self.assertIn("OBLIVION_CHAT_CONTEXT=8192", saved)
            self.assertIn("OBLIVION_USER_NAME=Melody", saved)

    def test_screen_commentary_is_preserved_as_conversation_context(self):
        app_source = open("src/oblivion/app.py", encoding="utf-8").read()
        self.assertIn('self.memory.remember_turn("assistant", text)', app_source)
        self.assertIn("This is a message the user actually received in chat", app_source)

    def test_empty_local_response_retries_with_a_fresh_embedded_completion(self):
        source = inspect.getsource(Companion.respond)
        self.assertIn("if not answer and not streamed_parts", source)
        self.assertIn("The embedded model returned an empty response", source)
        self.assertIn("self.local_runtime.complete", source)

    def test_vision_uses_the_same_embedded_model_as_chat(self):
        from pathlib import Path
        source = Path("src/oblivion/providers.py").read_text(encoding="utf-8")
        self.assertIn("self.local_runtime.complete", source)
        self.assertIn("image_bytes=image_bytes", source)
        self.assertNotIn("127.0.0.1", source)
        self.assertNotIn("/api/chat", source)

    def test_missing_model_id_uses_embedded_default(self):
        with patch.dict(os.environ, {}, clear=True):
            config = ChatConfig.from_environment()
        self.assertEqual(config.model_id, DEFAULT_CHAT_MODEL)
        self.assertEqual(DEFAULT_CHAT_MODEL, "qwen3.5-9b-q4")
        self.assertEqual(config.user_name, "")
        self.assertTrue(config.local_ready)

    def test_user_name_is_loaded_from_environment(self):
        with patch.dict(os.environ, {"OBLIVION_USER_NAME": "Melody"}, clear=True):
            config = ChatConfig.from_environment()
        self.assertEqual(config.user_name, "Melody")

    def test_explicit_embedded_model_id_takes_priority(self):
        with patch.dict(os.environ, {"OBLIVION_MODEL_ID": "custom/local-model"}, clear=True):
            config = ChatConfig.from_environment()
        self.assertEqual(config.model_id, "custom/local-model")

    def test_automatic_research_is_grounded_in_conversation_and_corrections(self):
        import inspect
        from oblivion.companion import Companion
        prompt_source = inspect.getsource(Companion.learn_from_experience)
        self.assertIn("Do not wait for the user to say 'research'", prompt_source)
        self.assertIn("user challenges or corrects a factual", prompt_source)
        self.assertIn("grounded in the actual conversation", prompt_source)
        self.assertIn("Pokémon Generation VI competitive builds", prompt_source)
        self.assertIn("visual-model descriptions as unverified hypotheses, not facts", prompt_source)
        self.assertIn("Never store a guessed application, activity, setting", prompt_source)
        self.assertIn("corroborated by foreground process/window metadata", prompt_source)
        self.assertIn("Never research an unrelated topic", prompt_source)


if __name__ == "__main__":
    unittest.main()
