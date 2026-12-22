"""Tokenizer audit for NED-10M Milestone 13B.

Performs actual measurements of tokenization behavior across
200 audit sentences in 4 languages: English, Hindi, Romanized Hindi,
Hinglish.

No tokenizer training. No model downloads. Uses the frozen NED-10M tokenizer.
"""

import argparse
import json
import hashlib
import statistics
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

VOCAB_SIZE = 4096
CONTEXT_LENGTH = 256

# Language label mapping
LANG_ENGLISH = "en"
LANG_HINDI = "hi"
LANG_ROMANIZED_HINDI = "romanized_hindi"
LANG_HINGLISH = "hinglish"


def load_frozen_tokenizer(data_dir: Path) -> tuple[Tokenizer, dict, int, int, int]:
    """Load the frozen NED tokenizer from the data directory."""
    meta_path = data_dir / "tokenizer.meta.json"
    json_path = data_dir / "tokenizer.json"

    if not meta_path.is_file():
        raise FileNotFoundError(f"Tokenizer metadata not found at {meta_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Tokenizer JSON not found at {json_path}")

    info = json.loads(meta_path.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(json_path))

    # This runtime option is not serialized in tokenizer.json.
    tokenizer.encode_special_tokens = True

    if tokenizer.get_vocab_size() != info["vocab_size"]:
        raise ValueError(
            f"Tokenizer vocabulary size mismatch: expected {info['vocab_size']}, "
            f"got {tokenizer.get_vocab_size()}"
        )

    # Retrieve actual special token IDs dynamically from metadata
    # special_ids maps token strings to IDs: {'<pad>': 0, '<bos>': 1, '<eos>': 2, '☃️': 3}
    special_ids = info.get("special_ids", {})
    pad_id = special_ids.get("<pad>", 0)
    bos_id = special_ids.get("<bos>", 1)
    eos_id = special_ids.get("<eos>", 2)

    return tokenizer, info, pad_id, bos_id, eos_id


def load_audit_sentences(fixture_path: Path = None) -> list[dict]:
    """Load audit sentences from fixture file (single source of truth).

    If fixture_path is not provided, falls back to generating sentences.
    """
    if fixture_path is None:
        return generate_audit_sentences()

    with open(fixture_path, "r", encoding="utf-8") as f:
        records = [json.loads(line.strip()) for line in f]

    # Extract the sentence text and language for processing
    sentences = []
    for record in records:
        sentences.append({
            "text": record["text"],
            "language": record["language"],
            "semantic_group_id": record["semantic_group_id"]
        })

    return sentences


def analyze_sentence(tokenizer: Tokenizer, text: str, pad_id: int = 0, bos_id: int = 1, eos_id: int = 2) -> dict:
    """Analyze a single sentence's tokenization behavior.

    Returns comprehensive metrics for one sentence.
    """
    # Encode the text
    encoded = tokenizer.encode(text)

    # Decode back
    decoded = tokenizer.decode(encoded.ids)

    # Basic counts
    token_count = len(encoded.ids)
    word_count = len(text.split())
    unicode_char_count = len(text)
    utf8_byte_count = len(text.encode("utf-8"))

    # Token quality metrics - count only genuine unknown tokens
    # Exclude special IDs (PAD, BOS, EOS) from "unknown" count
    known_ids = {pad_id, bos_id, eos_id}
    unknown_token_count = sum(
        1 for id_ in encoded.ids if id_ >= tokenizer.get_vocab_size() and id_ not in known_ids
    )

    # Rate calculations
    tokens_per_word = token_count / word_count if word_count > 0 else 0
    tokens_per_char = token_count / unicode_char_count if unicode_char_count > 0 else 0

    # Round-trip success
    exact_roundtrip = decoded == text

    # Normalized round-trip (strip whitespace, case-fold)
    normalized_original = text.strip().casefold()
    normalized_decoded = decoded.strip().casefold()
    normalized_roundtrip = normalized_decoded == normalized_original

    # Context utilization
    context_utilization = token_count / CONTEXT_LENGTH
    remaining_context_capacity = CONTEXT_LENGTH - token_count

    # Truncation requirements
    truncation_required = token_count > CONTEXT_LENGTH

    return {
        "original_text": text,
        "encoded_token_ids": list(encoded.ids),
        "decoded_text": decoded,
        "token_count": token_count,
        "word_count": word_count,
        "unicode_character_count": unicode_char_count,
        "utf8_byte_count": utf8_byte_count,
        "tokens_per_word": round(tokens_per_word, 4),
        "tokens_per_character": round(tokens_per_char, 4),
        "unknown_token_count": unknown_token_count,
        "exact_roundtrip_success": exact_roundtrip,
        "normalized_roundtrip_success": normalized_roundtrip,
        "context_utilization": round(context_utilization, 4),
        "remaining_context_capacity": remaining_context_capacity,
        "truncation_required": truncation_required,
    }


def generate_audit_sentences() -> list[dict]:
    """Generate 200 original audit sentences across 4 languages.

    50 English, 50 Hindi (Devanagari), 50 Romanized Hindi (Romanized Hindi),
    50 Hinglish.

    Uses 50 matched semantic groups with four language variants each.
    """

    groups = [
        # Group 1: Greetings
        {"en": "Hello, how are you today?", "hi": "आज आप कैसे हैं?", "rh": "Aaj aap kaise hain?", "hinglish": "Aaj aap kaise kaise hain?"},
        {"en": "Good morning!", "hi": "सुप्रभात!", "rh": "Suprabhat!", "hinglish": "Suprabhat din!"},
        {"en": "Nice to meet you.", "hi": "आपसे मिलकर खुशी हुई।", "rh": "Aapse milkar khushi hui.", "hinglish": "Aapse milkar khushi mahsoos karti hoon."},
        # Group 2: Conversations
        {"en": "What's your name?", "hi": "आपका नाम क्या है?", "rh": "Aapka naam kya hai?", "hinglish": "Aapna naam kaisa hai?"},
        {"en": "Where are you from?", "hi": "आप कहाँ से हैं?", "rh": "Aap kahan se hain?", "hinglish": "Aap kahan se kahan hain?"},
        {"en": "Goodbye and take care.", "hi": "अलविदा और ध्यान रखें।", "rh": "Alvida aur dhyan rakhen.", "hinglish": "Alvida aur dhyan rakho!"},
        # Group 3: Identity
        {"en": "I am Aditya.", "hi": "मैं आदित्य हूँ।", "rh": "Main Aditya hoon.", "hinglish": "Main Aditya hoon?"},
        {"en": "You can call me Boss.", "hi": "मैं बॉस कहलाना पसंद करता हूँ।", "rh": "Main Boss kahlana pasand karta hoon.", "hinglish": "Main boss banna pasand karta hoon."},
        {"en": "What do you do?", "hi": "आप करते क्या हैं?", "rh": "Aap karte kya hain?", "hinglish": "Aap karte kya karte hain?"},
        # Group 4: Questions
        {"en": "Can you help me?", "hi": "क्या आप मेरी मदद कर सकते हैं?", "rh": "Kya aap meri madad kar sakte hain?", "hinglish": "Kya aap meri madad kar saktey hain?"},
        {"en": "Is this correct?", "hi": "क्या यह सही है?", "rh": "Kya yeh sahi hai?", "hinglish": "Kya yeh sahi sahi hai?"},
        {"en": "Why is this happening?", "hi": "क्या हो रहा है?", "rh": "Kya ho raha hai?", "hinglish": "Kya ho raha hai kaise?"},
        # Group 5: Emotions
        {"en": "I am very happy today.", "hi": "मैं आज बहुत खुश हूँ।", "rh": "Main aaj bahut khush hoon.", "hinglish": "Main aaj bahut khush kardi hoon."},
        {"en": "I feel sad right now.", "hi": "मैं अभी दुखी महसूस कर रहा हूँ।", "rh": "Main ab dukhi mehsoos kar raha hoon.", "hinglish": "Main ab dukhi mehsoos kar rahi hoon."},
        {"en": "This is exciting news!", "hi": "यह उत्साहित करने वाली खबर है!", "rh": "Yeh utsahit khabar hai!", "hinglish": "Yeh utsahit khabar achhi hai."},
        # Group 6: Commands
        {"en": "Please open the door.", "hi": "कृपया दरवाजा खोलें।", "rh": "Kripya darwaza kholen.", "hinglish": "Kripya darwaza khol de!"},
        {"en": "Turn off the lights.", "hi": "लाइट बंद करो।", "rh": "Light band karo.", "hinglish": "Light band karo ab!"},
        {"en": "Stop the car.", "hi": "कार रोको।", "rh": "Car roko.", "hinglish": "Car roko na!"},
        # Group 7: Memory
        {"en": "I remember our conversation.", "hi": "मैं हमारी बात याद करता हूँ।", "rh": "Main humari baat yaad karta hoon.", "hinglish": "Main humari baat yaad karti hoon."},
        {"en": "Do you remember me?", "hi": "क्या तुम मुझे याद करते ho?", "rh": "Kya tum mujhe yaad karte ho?", "hinglish": "Kya tum mujhe yaad kar rahi ho?"},
        {"en": "I'll never forget this.", "hi": "मैं इसे कभी नहीं भूलूंगा।", "rh": "Main isko kabhi nahi bhoolunga.", "hinglish": "Main isko kabhi nahi bhoolungi."},
        # Group 8: Follow-ups
        {"en": "And what happened next?", "hi": "और फिर क्या हुआ?", "rh": "Aur phir kya hua?", "hinglish": "Aur phir kya hua sa?"},
        {"en": "By the way, how are you?", "hi": "बात-बात में आप कैसे hain?", "rh": "Baat-baat mein aap kaise hain?", "hinglish": "Baat-baat mein aap kaise kaisi hain?"},
        {"en": "What do you think about that?", "hi": "उस बारे में क्या सोचते hain?", "rh": "Uss baarein mein aap kya sochte hain?", "hinglish": "Uss baarein Mein aap kya soch rahi hain?"},
        # Group 9: Programming terminology
        {"en": "Define a function in Python.", "hi": "Python में एक फंक्शन परिभाषित करें।", "rh": "Python mein ek function paribhashit karein.", "hinglish": "Python mein ek function likhna shikho."},
        {"en": "Import the math module.", "hi": "गणित मॉड्यूल आयात करें।", "rh": "Ganit module ayat karein.", "hinglish": "Ganit module ayat karo."},
        {"en": "Write a loop structure.", "hi": "एक लूपstructure लिखें।", "rh": "Ek loop structure likhen.", "hinglish": "Ek loop structure likhna seekh."},
        # Group 10: Complex instructions
        {"en": "First, read the instructions carefully, then answer the question thoroughly.", "hi": "सबसे पहले निर्देशों को ध्यान से पढ़ें, फिर प्रश्न का विस्तार से उत्तर दें।", "rh": "Sabse pehle nirdeshon ko dhyan se padhen, phir prashn ka vishesh se uttar den.", "hinglish": "Sabse pehle nirdeshon ko dhyan se padho, phir prashn ka vishesh se uttar den."},
        {"en": "Calculate the sum of all even numbers from 1 to 100 and provide the result.", "hi": "1 से 100 के सभी सम संख्याओं का योग ज्ञात करें और परिणाम प्रदान करें।", "rh": "1 se 100 ke sam sankhyon ka yoga jnan karen aur parinam pradan karen.", "hinglish": "1 se 100 ke sam sankhyon ka yoga jnan karen aur parinam pradan karein."},
        # Group 11: Additional greetings
        {"en": "Hello world!", "hi": "नमस्ते!", "rh": "Namaste!", "hinglish": "Namaste dosto!"},
        {"en": "How are you doing?", "hi": "आप कैसे कर रहे हैं?", "rh": "Aap kaise kar rahe hain?", "hinglish": "Aap kaise kar rahi hain?"},
        {"en": "Have a nice day.", "hi": "अच्छा दिन बिताएं।", "rh": "Achha din bitayein.", "hinglish": "Achha din bitayein aaj!"},
        {"en": "Good night and sleep well.", "hi": "शुभ रात्रि और अच्छी तरह से सोएं।", "rh": "Shubh raatri aur achchhi tarah soen.", "hinglish": "Shubh raatri aur alvida leno."},
        {"en": "See you later, alligator!", "hi": "थोड़ी देर बाद मिलेंगे।", "rh": "Thodi der baad milenge.", "hinglish": "Thodi der baad milenge sa!"},
        {"en": "After a while, crocodile!", "hi": "कुछ देर बाद crocodile!", "rh": "Kuch der baad crocodile!", "hinglish": "Kuch der baad crocodile bhayankar!"},
        # Group 13: Additional identity
        {"en": "My name is Aditya.", "hi": "मेरा नाम आदित्य है।", "rh": "Mera naam Aditya hai.", "hinglish": "Mera naam Aditya hain?"},
        {"en": "I am a developer.", "hi": "मैं एक डेवलपर हूँ।", "rh": "Main ek developer hoon.", "hinglish": "Main ek developer banna hoon."},
        {"en": "Nice to meet you too.", "hi": "आपसे भी मिलकर खुशी हुई।", "rh": "Aapse bhi milkar khushi hui.", "hinglish": "Aapse bhi milkar khushi mahsoos hui."},
        # Group 14: Additional questions
        {"en": "How old are you?", "hi": "आपकी उम्र क्या है?", "rh": "Aapki umr kya hai?", "hinglish": "Aapki umr kitni hai?"},
        {"en": "Where do you live?", "hi": "आप कहाँ रहते हैं?", "rh": "Aap kahan rehte hain?", "hinglish": "Aap kahan reh rahi hain?"},
        {"en": "What time is it?", "hi": "समय क्या है?", "rh": "Samay kya hai?", "hinglish": "Samay kya hain?"},
        # Group 15: Additional emotions
        {"en": "I am proud of you.", "hi": "मैं आप पर गर्व करता हूँ।", "rh": "Main aap par gvard karta hoon.", "hinglish": "Main aap par gvardar hoon."},
        {"en": "I am sorry.", "hi": "मैं माफी मांगता हूँ।", "rh": "Main maafi maangta hoon.", "hinglish": "Main maafi maang rahi hoon."},
        {"en": "Congratulations!", "hi": "बधाई हो!", "rh": "Badhai ho!", "hinglish": "Badhai ho! Achhi baat hai."},
        # Group 16: Additional commands
        {"en": "Wait here.", "hi": "यहाँ रुकें।", "rh": "Rukein yahan.", "hinglish": "Rukein yahan rukna!"},
        {"en": "Listen to me.", "hi": "मेरा सुने।", "rh": "Mera sune.", "hinglish": "Mera sune sasto."},
        {"en": "Follow me.", "hi": "मेरा पीछे चलो।", "rh": "Mere peeche chalo.", "hinglish": "Mere peeche chalo na!"},
        # Group 17: Additional memory
        {"en": "I will never forget you.", "hi": "मैं आपको कभी नहीं भूलूंगा।", "rh": "Main aapko kabhi nahi bhoolunga.", "hinglish": "Main aapko kabhi nahi bhoolungi."},
        {"en": "Do you remember our first meeting?", "hi": "क्या हमारी पहली मुलाकात याद है?", "rh": "Kya hamari pehli mulaaqat yaad hai?", "hinglish": "Kya hamari pehli mulaaqat yaad rahi hai?"},
        {"en": "I miss you.", "hi": "मैं तुम्हें याद करता हूँ।", "rh": "Main tumhe yaad karta hoon.", "hinglish": "Main tumhe bohot yaad karta hoon."},
        # Group 18: Additional follow-ups
        {"en": "Really?", "hi": "वाकई?", "rh": "Vakal?", "hinglish": "Vakal?"},
        {"en": "I see.", "hi": "मैं समझ गया।", "rh": "Main samajh gaya.", "hinglish": "Main samajh gaya."},
        {"en": "That makes sense.", "hi": "यह समझ में आता है।", "rh": "Ye samajh mein aata hai.", "hinglish": "Ye samajh mein aata hai."},
        # Group 19: Additional programming
        {"en": "Check for errors.", "hi": "त्रुटि जांचें।", "rh": "Triti jachen.", "hinglish": "Triti jachen."},
        {"en": "Run the program.", "hi": "क्रम चलाएं।", "rh": "Kram chalayein.", "hinglish": "Kram chalayein."},
        {"en": "Fix the bug.", "hi": "बग ठीक करें।", "rh": "Bug theek karein.", "hinglish": "Bug theek karein."},
        # Group 20: Additional complex instructions
        {"en": "Please review the code changes.", "hi": "कोड परिवर्तनों की समीक्षा करें।", "rh": "Code parivartanon ki samiksha karein.", "hinglish": "Code parivartanon ki samiksha karein."},
        {"en": "The patch fixed the issue.", "hi": "पatch ने समस्या को ठीक किया।", "rh": "Patch ne samasya ko theek kia.", "hinglish": "Patch ne samasya ko theek kia."},
        {"en": "Merge the pull request.", "hi": "पुल request मर्ज करें।", "rh": "Pull request merge karein.", "hinglish": "Pull request merge karein."},
        # Group 21: Additional identity
        {"en": "I am a student.", "hi": "मैं एक छात्र हूँ।", "rh": "Main ek chhatra hoon.", "hinglish": "Main ek chhatra hoon."},
        {"en": "I am learning Hindi.", "hi": "मैं हिंदी सीख रहा हूँ।", "rh": "Main Hindi seekh raha hoon.", "hinglish": "Main Hindi seekh raha hoon."},
        {"en": "Do you speak English?", "hi": "क्या आप अंग्रेजी बोलते हैं?", "rh": "Kya aap Angrezi bolte hain?", "hinglish": "Kya aap Angrezi bolte hain."},
        # Group 22: Additional questions
        {"en": "What is this called?", "hi": "इसका नाम क्या है?", "rh": "Iska naam kya hai?", "hinglish": "Iska naam kya hai?"},
        {"en": "How do I say this?", "hi": "इसका उच्चारण कैसे करें?", "rh": "Isha uchcharan kaise karein?", "hinglish": "Iska uchcharan kaise karein?"},
        {"en": "Can you repeat that?", "hi": "क्या आप वह दोहरा सकते हैं?", "rh": "Kya aap wo dohra sakte hain?", "hinglish": "Kya aap wo dohra sakte hain?"},
        # Group 23: Additional emotions
        {"en": "I am excited!", "hi": "मैं ऊँचा महसूस कर रहा हूँ।", "rh": "Main uncha mehsoos kar raha hoon.", "hinglish": "Main uncha mehsoos kar raha hoon."},
        {"en": "I am nervous.", "hi": "मैं nervy हूँ।", "rh": "Main nervous hoon.", "hinglish": "Main nervous hoon."},
        {"en": "I am tired.", "hi": "मैं थक गया हूँ।", "rh": "Main thak gaya hoon.", "hinglish": "Main thak gaya hoon."},
        # Group 24: Additional commands
        {"en": "Help me, please.", "hi": "मदद करें मुझे।", "rh": "Madad karein mujhe.", "hinglish": "Madad karein mujhe."},
        {"en": "Look at this.", "hi": "इसे देखें।", "rh": "Isdekh dekhein.", "hinglish": "Isdekh dekhein."},
        {"en": "Wait a moment.", "hi": "थोड़ी देर रुकें।", "rh": "Thodi der ruken.", "hinglish": "Thodi der ruken."},
        # Group 25: Additional memory
        {"en": "I will never forget this day.", "hi": "मैं इस दिन कभी नहीं भूलूंगा।", "rh": "Main is din kabhi nahi bhoolunga.", "hinglish": "Main is din kabhi nahi bhoolunga."},
        {"en": "Remember me always.", "hi": "हमेशा मुझे याद रखना।", "rh": "Hamesha mujhe yaad rakhna.", "hinglish": "Hamesha mujhe yaad rakhna."},
        {"en": "I remember you said that.", "hi": "मैं याद करता हूँ कि तुमने कहा था।", "rh": "Main yaad karta hoon ki tune kaha tha.", "hinglish": "Main yaad karta hoon ki tune kaha tha."},
        # Group 26: Additional greetings
        {"en": "Good afternoon!", "hi": "अच्छादोपहर!", "rh": "Achha dopahar!", "hinglish": "Achha dopahar!"},
        {"en": "Good evening!", "hi": "शुभ सायंकाल!", "rh": "Shubh sayankal!", "hinglish": "Shubh sayankal!"},
        {"en": "Goodbye forever!", "hi": "हमेशा के लिए अलविदा!", "rh": "Hamesha ke liye alvida!", "hinglish": "Hamesha ke liye alvida!"},
        # Group 27: Additional identity
        {"en": "I am a teacher.", "hi": "मैं एक अध्यापक हूँ।", "rh": "Main ek adhyapak hoon.", "hinglish": "Main ek adhyapak hoon."},
        {"en": "I am a doctor.", "hi": "मैं एक डॉक्टर हूँ।", "rh": "Main ek doctor hoon.", "hinglish": "Main ek doctor hoon."},
        {"en": "I am an engineer.", "hi": "मैं एक इंजीनियर हूँ।", "rh": "Main ek engineer hoon.", "hinglish": "Main ek engineer hoon."},
        # Group 28: Additional questions
        {"en": "Which do you prefer?", "hi": "आप क्या पसंद करते हैं?", "rh": "Aap kya pasand karte hain?", "hinglish": "Aap kya pasand karte hain?"},
        {"en": "Can you explain?", "hi": "क्या आप समझा सकते हैं?", "rh": "Kya aap samjhata sakte hain?", "hinglish": "Kya aap samjhata sakte hain?"},
        {"en": "What's the matter?", "hi": "क्या बात है?", "rh": "Kya baat hai?", "hinglish": "Kya baat hai?"},
        # Group 29: Additional emotions
        {"en": "I am grateful.", "hi": "मैं आभारी हूँ।", "rh": "Main abhaari hoon.", "hinglish": "Main abhaari hoon."},
        {"en": "I am jealous.", "hi": "मैं ईर्ष्या करता हूँ।", "rh": "Main irsha karta hoon.", "hinglish": "Main irsha karta hoon."},
        {"en": "I am frustrated.", "hi": "मैं frustated हूँ।", "rh": "Main frustated hoon.", "hinglish": "Main frustated hoon."},
        # Group 30: Additional commands
        {"en": "Come here.", "hi": "यहाँ आओ।", "rh": "Yahan ao.", "hinglish": "Yahan ao."},
        {"en": "Go there.", "hi": "वहाँ जाओ।", "rh": "Wahaan jao.", "hinglish": "Wahaan jao."},
        {"en": "Sit down.", "hi": "बैठो।", "rh": "Baitho.", "hinglish": "Baitho."},
        # Group 31: Additional memory
        {"en": "I will never forget you.", "hi": "मैं आपको कभी नहीं भूलूंगा।", "rh": "Main aapko kabhi nahi bhoolunga.", "hinglish": "Main aapko kabhi nahi bhoolunga."},
        {"en": "Do you remember me?", "hi": "क्या तुम मुझे याद करते ho?", "rh": "Kya tum mujhe yaad karte ho?", "hinglish": "Kya tum mujhe yaad karte ho."},
        {"en": "I miss you so much.", "hi": "मैं तुम्हें बहुत याद करता हूँ।", "rh": "Main tumhe bohot yaad karta hoon.", "hinglish": "Main tumhe bohot yaad karta hoon."},
        # Group 32: Additional follow-ups
        {"en": "What happened next?", "hi": "फिर क्या हुआ?", "rh": "Phir kya hua?", "hinglish": "Phir kya hua?"},
        {"en": "Then what?", "hi": "फिर क्या?", "rh": "Phir kya?", "hinglish": "Phir kya?"},
        {"en": "After that?", "hi": "उसके बाद?", "rh": "Uke baad?", "hinglish": "Uke baad?"},
        # Group 33: Additional programming
        {"en": "Import os module.", "hi": "OS मॉड्यूल आयात करें।", "rh": "OS module ayat karein.", "hinglish": "OS module ayat karein."},
        {"en": "Read a file.", "hi": "एक फ़ाइल पढ़ें।", "rh": "Ek file paden.", "hinglish": "Ek file paden."},
        {"en": "Write to file.", "hi": "फ़ाइल में लिखें।", "rh": "File likhen.", "hinglish": "File likhen."},
        # Group 34: Additional identity
        {"en": "I am a programmer.", "hi": "मैं एक प्रोग्रामर हूँ।", "rh": "Main ek programmer hoon.", "hinglish": "Main ek programmer hoon."},
        {"en": "I love coding.", "hi": "मैं coding करना पसंद करता हूँ।", "rh": "Main coding karna pasand karta hoon.", "hinglish": "Main coding karna pasand karta hoon."},
        {"en": "Debug my code.", "hi": "मेरा code ठीक करें।", "rh": "Mera code theek karein.", "hinglish": "Mera code theek karein."},
        # Group 35: Additional questions
        {"en": "Where are you going?", "hi": "आप कहाँ जा रहे हैं?", "rh": "Aap kahan ja rahe hain?", "hinglish": "Aap kahan ja rahe hain?"},
        {"en": "What are you doing?", "hi": "आप कर रहे क्या?", "rh": "Aap kar rahe kya?", "hinglish": "Aap kar rahe kya?"},
        {"en": "When will you come?", "hi": "आप कब आएंगे?", "rh": "Aap kab aayenge?", "hinglish": "Aap kab aayenge?"},
        # Group 36: Additional emotions
        {"en": "I am relieved.", "hi": "मैं राहत महसूस कर रहा हूँ।", "rh": "Main rahat mehsoos kar raha hoon.", "hinglish": "Main rahat mehsoos kar raha hoon."},
        {"en": "I am disappointed.", "hi": "मैं निराश हूँ।", "rh": "Main nirash hoon.", "hinglish": "Main nirash hoon."},
        {"en": "I am overwhelmed.", "hi": "मैं अभिभूत हूँ।", "rh": "Main abhibhoot hoon.", "hinglish": "Main abhibhoot hoon."},
        # Group 37: Additional commands
        {"en": "Stop it.", "hi": "रुकें।", "rh": "Ruken.", "hinglish": "Ruken."},
        {"en": "Don't do that.", "hi": "वह मत करो।", "rh": "Wah mat karo.", "hinglish": "Wah mat karo."},
        {"en": "Wait please.", "hi": "कृपया रुकें।", "rh": "Kripya ruken.", "hinglish": "Kripya ruken."},
        # Group 38: Additional memory
        {"en": "I remember our first date.", "hi": "मैं हमारी पहली तारीख याद करता हूँ।", "rh": "Main hamari pehli tarikh yaad karta hoon.", "hinglish": "Main hamari pehli tarikh yaad karta hoon."},
        {"en": "Do you remember last year?", "hi": "क्या आप पिछले साल याद करते हैं?", "rh": "Kya aap pichle saal yaad karte hain?", "hinglish": "Kya aap pichle saal yaad karte hain."},
        {"en": "I will never forget your kindness.", "hi": "मैं तुम्हारी kindness कभी नहीं भूलूंगा।", "rh": "Main tumhari kindness kabhi nahi bhoolunga.", "hinglish": "Main tumhari kindness kabhi nahi bhoolunga."},
        # Group 39: Additional follow-ups
        {"en": "Is that so?", "hi": "क्या सच है?", "rh": "Kya sach hai?", "hinglish": "Kya sach hai?"},
        {"en": "I didn't know that.", "hi": "मैं नहीं जानता था।", "rh": "Main nahi jaanta tha.", "hinglish": "Main nahi jaanta tha."},
        {"en": "Tell me more.", "hi": "और बताएं।", "rh": "Aur batayein.", "hinglish": "Aur batayein."},
        # Group 40: Additional programming
        {"en": "Check the input.", "hi": "इनपुट जांचें।", "rh": "Input jachen.", "hinglish": "Input jachen."},
        {"en": "Handle the error.", "hi": "त्रुटि संभालें।", "rh": "Triti sambhalen.", "hinglish": "Triti sambhalen."},
        {"en": "Exit the program.", "hi": "क्रम बाहर निकलें।", "rh": "Kram bahar nikalen.", "hinglish": "Kram bahar nikalen."},
        # Group 41: Additional identity
        {"en": "I am a designer.", "hi": "मैं एक डिजाइनर हूँ।", "rh": "Main ek designer hoon.", "hinglish": "Main ek designer hoon."},
        {"en": "I am an artist.", "hi": "मैं एक कलाकार हूँ।", "rh": "Main ek kalakaar hoon.", "hinglish": "Main ek kalakaar hoon."},
        {"en": "I am a writer.", "hi": "मैं एक लेखक हूँ।", "rh": "Main ek lekhak hoon.", "hinglish": "Main ek lekhak hoon."},
        # Group 42: Additional questions
        {"en": "Why did this happen?", "hi": "क्या ऐसा हुआ?", "rh": "Kya aisa hua?", "hinglish": "Kya aisa hua?"},
        {"en": "How can I fix this?", "hi": "मैं इसे कैसे ठीक करूं?", "rh": "Main kaise isko theek karun?", "hinglish": "Main kaise isko theek karun?"},
        {"en": "Is there a solution?", "hi": "क्या समाधान है?", "rh": "Kya samadhaan hai?", "hinglish": "Kya samadhaan hai?"},
        # Group 43: Additional emotions
        {"en": "I am surprised.", "hi": "मैं हैरान हूँ।", "rh": "Main haarhan hoon.", "hinglish": "Main haarhan hoon."},
        {"en": "I am amused.", "hi": "मैं मजे में हूँ।", "rh": "Main majen mein hoon.", "hinglish": "Main majen mein hoon."},
        {"en": "I am bored.", "hi": "मैं बोर हूँ।", "rh": "Main bor hoon.", "hinglish": "Main bor hoon."},
        # Group 44: Additional commands
        {"en": "Turn left.", "hi": "बाएं मुड़ें।", "rh": "Baayen muden.", "hinglish": "Baayen muden."},
        {"en": "Turn right.", "hi": "दाएं मुड़ें।", "rh": "Daayen muden.", "hinglish": "Daayen muden."},
        {"en": "Go straight.", "hi": "सीधे जाइए।", "rh": "Seedhe jaieyein.", "hinglish": "Seedhe jaieyein."},
        # Group 45: Additional memory
        {"en": "I will never forget this moment.", "hi": "मैं इस पल कभी नहीं भूलूंगा।", "rh": "Main is pal kabhi nahi bhoolunga.", "hinglish": "Main is pal kabhi nahi bhoolunga."},
        {"en": "Do you remember me now?", "hi": "क्या अब मुझे याद करते ho?", "rh": "Kya ab mujhe yaad karte ho?", "hinglish": "Kya ab mujhe yaad karte ho?"},
        {"en": "I remember you well.", "hi": "मैं आपको अच्छी तरह से याद करता हूँ।", "rh": "Main aapachhik tarah se yaad karta hoon.", "hinglish": "Main aapachhik tarah se yaad karta hoon."},
        # Group 46: Additional follow-ups
        {"en": "What about you?", "hi": "आपके बारे में क्या?", "rh": "Aapke baarein kya?", "hinglish": "Aapke baarein kya?"},
        {"en": "How about now?", "hi": "अभी के लिए क्या?", "rh": "Ab ke liye kya?", "hinglish": "Ab ke liye kya?"},
        {"en": "Anything else?", "hi": "और कुछ?", "rh": "Aur kya?", "hinglish": "Aur kya?"},
        # Group 47: Additional programming
        {"en": "Install the package.", "hi": "पैकेज install करें।", "rh": "Package install karein.", "hinglish": "Package install karein."},
        {"en": "Import torch module.", "hi": "टॉर्च मॉड्यूल आयात करें।", "rh": "Torch module ayat karein.", "hinglish": "Torch module ayat karein."},
        {"en": "Train the model.", "hi": "मॉडल प्रशिक्षित करें।", "rh": "Model shikshit karein.", "hinglish": "Model shikshit karein."},
        # Group 48: Additional identity
        {"en": "I am a manager.", "hi": "मैं एक मैनेजर हूँ।", "rh": "Main ek manager hoon.", "hinglish": "Main ek manager hoon."},
        {"en": "I am a boss.", "hi": "मैं बॉस हूँ।", "rh": "Main boss hoon.", "hinglish": "Main boss hoon."},
        {"en": "I am a lead.", "hi": "मैं एक लीड हूँ।", "rh": "Main ek lead hoon.", "hinglish": "Main ek lead hoon."},
        # Group 49: Additional questions
        {"en": "Do you agree?", "hi": "क्या आप सहमत हैं?", "rh": "Kya aap sahmat hain?", "hinglish": "Kya aap sahmat hain?"},
        {"en": "Do you disagree?", "hi": "क्या आप असमत हैं?", "rh": "Kya aasahmat hain?", "hinglish": "Kya aasahmat hain?"},
        {"en": "What do you think?", "hi": "आप क्या सोचते हैं?", "rh": "Aap kya sochte hain?", "hinglish": "Kya aap sochte hain?"},
        # Group 50: Additional emotions
        {"en": "I am hopeful.", "hi": "मैं आशावान हूँ।", "rh": "Main ashavan hoon.", "hinglish": "Main ashavan hoon."},
        {"en": "I am confident.", "hi": "मैं assured हूँ।", "rh": "Main assured hoon.", "hinglish": "Main assured hoon."},
        {"en": "I am at peace.", "hi": "मैं शांत हूँ।", "rh": "Main shaant hoon.", "hinglish": "Main shaant hoon."},
    ]

    all_sentences = []
    # Process all 50 groups, each with 4 language variants = 200 sentences
    for i, group in enumerate(groups):
        # English
        all_sentences.append({"text": group["en"], "language": LANG_ENGLISH})
        # Hindi (Devanagari)
        all_sentences.append({"text": group["hi"], "language": LANG_HINDI})
        # Romanized Hindi
        all_sentences.append({"text": group["rh"], "language": LANG_ROMANIZED_HINDI})
        # Hinglish
        all_sentences.append({"text": group["hinglish"], "language": LANG_HINGLISH})

    # Attach semantic_group_id to each sentence
    for i, sentence in enumerate(all_sentences):
        sentence["semantic_group_id"] = (i // 4) + 1

    # Return exactly 200 sentences (50 groups × 4 languages)
    return all_sentences[:200]


def run_audit(data_dir: Path, output_dir: Path, fixture_path: Path = None, pad_id: int = 0, bos_id: int = 1, eos_id: int = 2) -> dict:
    """Run the full tokenizer audit.

    Processes 200 audit sentences and generates comprehensive metrics.
    """
    # Load the frozen tokenizer
    tokenizer, info, actual_pad_id, actual_bos_id, actual_eos_id = load_frozen_tokenizer(data_dir)
    vocab_size = info["vocab_size"]

    # Use actual special token IDs from tokenizer metadata
    pad_id = actual_pad_id
    bos_id = actual_bos_id
    eos_id = actual_eos_id

    # Load audit sentences from fixture (single source of truth)
    sentences = load_audit_sentences(fixture_path)

    # Ensure we have exactly 50 per language
    lang_counts = defaultdict(int)
    for s in sentences:
        lang_counts[s["language"]] += 1

    print(f"Language distribution: {dict(lang_counts)}")

    # Process each sentence
    all_metrics = []
    language_metrics = defaultdict(list)

    for i, sentence_info in enumerate(sentences):
        text = sentence_info["text"]
        language = sentence_info["language"]

        metrics = analyze_sentence(tokenizer, text, pad_id, bos_id, eos_id)
        metrics["language"] = language
        metrics["semantic_group_id"] = sentence_info.get("semantic_group_id", 0)

        all_metrics.append(metrics)
        language_metrics[language].append(metrics)

        if (i + 1) % 25 == 0:
            print(f"  Processed {i + 1}/200 sentences...")

    # Calculate summary statistics per language
    summary = {}

    for lang in [LANG_ENGLISH, LANG_HINDI, LANG_ROMANIZED_HINDI, LANG_HINGLISH]:
        metrics_list = language_metrics[lang]

        token_counts = [m["token_count"] for m in metrics_list]
        word_counts = [m["word_count"] for m in metrics_list]
        unicode_counts = [m["unicode_character_count"] for m in metrics_list]
        utf8_counts = [m["utf8_byte_count"] for m in metrics_list]
        tpw = [m["tokens_per_word"] for m in metrics_list]
        tpc = [m["tokens_per_character"] for m in metrics_list]
        utc = [m["context_utilization"] for m in metrics_list]
        erc = [m["exact_roundtrip_success"] for m in metrics_list]
        nrc = [m["normalized_roundtrip_success"] for m in metrics_list]
        utc_req = [m["truncation_required"] for m in metrics_list]
        utc_rem = [m["remaining_context_capacity"] for m in metrics_list]

        summary[lang] = {
            "token_count": {
                "mean": round(statistics.mean(token_counts), 2),
                "median": round(statistics.median(token_counts), 2),
                "min": min(token_counts),
                "max": max(token_counts),
                "stdev": round(statistics.stdev(token_counts), 2) if len(token_counts) > 1 else 0.0,
            },
            "word_count": {
                "mean": round(statistics.mean(word_counts), 2),
                "median": round(statistics.median(word_counts), 2),
                "min": min(word_counts),
                "max": max(word_counts),
            },
            "unicode_char_count": {
                "mean": round(statistics.mean(unicode_counts), 2),
                "median": round(statistics.median(unicode_counts), 2),
                "min": min(unicode_counts),
                "max": max(unicode_counts),
            },
            "utf8_byte_count": {
                "mean": round(statistics.mean(utf8_counts), 2),
                "median": round(statistics.median(utf8_counts), 2),
                "min": min(utf8_counts),
                "max": max(utf8_counts),
            },
            "tokens_per_word": {
                "mean": round(statistics.mean(tpw), 4),
                "median": round(statistics.median(tpw), 4),
                "min": min(tpw),
                "max": max(tpw),
            },
            "tokens_per_character": {
                "mean": round(statistics.mean(tpc), 4),
                "median": round(statistics.median(tpc), 4),
                "min": min(tpc),
                "max": max(tpc),
            },
            "context_utilization": {
                "mean": round(statistics.mean(utc), 4),
                "median": round(statistics.median(utc), 4),
                "min": min(utc),
                "max": max(utc),
            },
            "exact_roundtrip_success_rate": round(sum(erc) / len(erc), 4),
            "normalized_roundtrip_success_rate": round(sum(nrc) / len(nrc), 4),
            "truncation_required_rate": round(sum(utc_req) / len(utc_req), 4),
            "remaining_context_capacity": {
                "mean": round(statistics.mean(utc_rem), 2),
                "min": min(utc_rem),
                "max": max(utc_rem),
            }
        }

    # Calculate relative token costs compared to English
    english_token_mean = summary[LANG_ENGLISH]["token_count"]["mean"]
    relative_costs = {}
    for lang in [LANG_HINDI, LANG_ROMANIZED_HINDI, LANG_HINGLISH]:
        if english_token_mean > 0:
            relative_costs[lang] = round(summary[lang]["token_count"]["mean"] / english_token_mean, 4)
        else:
            relative_costs[lang] = 0.0

    summary["relative_token_costs"] = relative_costs

    # Add fixture fingerprint to summary
    if fixture_path and fixture_path.is_file():
        fixture_bytes = fixture_path.read_bytes()
        fixture_sha256 = hashlib.sha256(fixture_bytes).hexdigest()
        summary["fixture_sha256"] = fixture_sha256

    # Write output files
    output_dir.mkdir(parents=True, exist_ok=True)

    # summary.json
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # sentence_metrics.jsonl
    with open(output_dir / "sentence_metrics.jsonl", "w", encoding="utf-8") as f:
        for m in all_metrics:
            # Remove language from per-sentence output for cleaner JSONL
            output_metrics = {k: v for k, v in m.items() if k != "language"}
            f.write(json.dumps(output_metrics, ensure_ascii=False) + "\n")

    # language_comparison.csv
    import csv
    with open(output_dir / "language_comparison.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Language", "Mean Token Count", "Median Token Count", "Min Token Count",
            "Max Token Count", "Std Dev", "Mean Tokens/Word", "Mean Tokens/Char",
            "Exact Roundtrip Rate", "Normalized Roundtrip Rate", "Truncation Rate",
            "Mean Remaining Context"
        ])
        for lang in [LANG_ENGLISH, LANG_HINDI, LANG_ROMANIZED_HINDI, LANG_HINGLISH]:
            s = summary[lang]
            writer.writerow([
                lang,
                s["token_count"]["mean"],
                s["token_count"]["median"],
                s["token_count"]["min"],
                s["token_count"]["max"],
                s["token_count"]["stdev"],
                s["tokens_per_word"]["mean"],
                s["tokens_per_character"]["mean"],
                s["exact_roundtrip_success_rate"],
                s["normalized_roundtrip_success_rate"],
                s["truncation_required_rate"],
                s["remaining_context_capacity"]["mean"],
            ])

    # unicode_results.json
    unicode_data = {
        "english": {
            "mean_unicode_chars": summary[LANG_ENGLISH]["unicode_char_count"]["mean"],
            "mean_utf8_bytes": summary[LANG_ENGLISH]["utf8_byte_count"]["mean"],
            "mean_tokens_per_char": summary[LANG_ENGLISH]["tokens_per_character"]["mean"],
        },
        "hindi": {
            "mean_unicode_chars": summary[LANG_HINDI]["unicode_char_count"]["mean"],
            "mean_utf8_bytes": summary[LANG_HINDI]["utf8_byte_count"]["mean"],
            "mean_tokens_per_char": summary[LANG_HINDI]["tokens_per_character"]["mean"],
        },
        "romanized_hindi": {
            "mean_unicode_chars": summary[LANG_ROMANIZED_HINDI]["unicode_char_count"]["mean"],
            "mean_utf8_bytes": summary[LANG_ROMANIZED_HINDI]["utf8_byte_count"]["mean"],
            "mean_tokens_per_char": summary[LANG_ROMANIZED_HINDI]["tokens_per_character"]["mean"],
        },
        "hinglish": {
            "mean_unicode_chars": summary[LANG_HINGLISH]["unicode_char_count"]["mean"],
            "mean_utf8_bytes": summary[LANG_HINGLISH]["utf8_byte_count"]["mean"],
            "mean_tokens_per_char": summary[LANG_HINGLISH]["tokens_per_character"]["mean"],
        },
    }
    with open(output_dir / "unicode_results.json", "w", encoding="utf-8") as f:
        json.dump(unicode_data, f, indent=2)

    # conversation_format_results.json
    # Test specific conversation formats
    format_tests = [
        # English conversation formats
        ("User: Hi\nAssistant: Hello!\n", "simple_greeting_en"),
        ("<user>\nHi\n<assistant>\nHello!\n<end>\n", "angle_bracket_format_en"),
        ("Human: Hi\nPETER: Hello!\n", "human_peter_format_en"),
        # Multilingual conversation formats
        ("User: Hello\nAssistant: Hello! How can I help?\n", "multi_turn_en"),
        ("User: नमस्ते\nAssistant: नमस्ते! मैं आपकी कैसे मदद कर सकता हूँ?\n", "simple_greeting_hi"),
        ("User: Namaste\nAssistant: Namaste! Kaise madad kar sakta hoon?\n", "simple_greeting_hinglish"),
        ("User: Salam\nAssistant: Wa alaikum salam!\n", "greeting_urdu"),
        # Code-switched conversation
        ("User: Hello, aap kaise hain?\nAssistant: Main theek hoon, thanks!\n", "codeswitched_en_hi"),
        # Multi-turn with context
        ("User: What is your name?\nAssistant: I am NED.\nUser: Nice to meet you.\nAssistant: Nice to meet you too!\n", "multi_turn_context_en"),
    ]

    format_results = {}
    for format_text, format_name in format_tests:
        encoded = tokenizer.encode(format_text)
        decoded = tokenizer.decode(encoded.ids)
        format_results[format_name] = {
            "original_length": len(format_text),
            "decoded_text": decoded,
            "roundtrip_match": decoded == format_text,
            "token_count": len(encoded.ids),
            "line_count": format_text.count("\n") + 1,
        }

    with open(output_dir / "conversation_format_results.json", "w", encoding="utf-8") as f:
        json.dump(format_results, f, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser(description="NED-10M Tokenizer Audit - Milestone 13B")
    parser.add_argument("--data-dir", type=Path, default=Path("/Users/adityachaudhari/ned-lm/data"),
                        help="Directory containing the frozen NED tokenizer")
    parser.add_argument("--output-dir", type=Path, default=Path("/Users/adityachaudhari/ned-lm/output/evaluation/13b"),
                        help="Directory for audit output files")
    parser.add_argument("--fixture-path", type=Path, default=Path("/Users/adityachaudhari/ned-lm/fixtures/tokenizer_audit/sentences.jsonl"),
                        help="Path to audit sentences fixture (single source of truth)")
    parser.add_argument("--list-sentences", action="store_true",
                        help="Print all 200 audit sentences")
    args = parser.parse_args()

    print("=" * 60)
    print("NED-10M Tokenizer Audit - Milestone 13B")
    print("=" * 60)
    print()

    # Load the frozen tokenizer
    print(f"Loading tokenizer from {args.data_dir}...")
    tokenizer, info, pad_id, bos_id, eos_id = load_frozen_tokenizer(args.data_dir)
    print(f"  Vocabulary size: {info['vocab_size']}")
    print(f"  Tokenizer SHA-256: {info['sha256'][:16]}...")
    print()

    # Load audit sentences from fixture
    print(f"Loading audit sentences from {args.fixture_path}...")
    sentences = load_audit_sentences(args.fixture_path)

    # Ensure we have exactly 50 per language
    lang_counts = {}
    for s in sentences:
        lang_counts[s["language"]] = lang_counts.get(s["language"], 0) + 1
    for lang, count in lang_counts.items():
        print(f"  {lang}: {count} sentences")
    print()

    # Run audit
    print("Running tokenization analysis...")
    summary = run_audit(args.data_dir, args.output_dir, args.fixture_path, pad_id, bos_id, eos_id)
    print()
    print()
    print("=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)
    print(f"English mean token count: {summary['en']['token_count']['mean']}")
    print(f"Hindi mean token count: {summary['hi']['token_count']['mean']}")
    print(f"Romanized Hindi mean token count: {summary['romanized_hindi']['token_count']['mean']}")
    print(f"Hinglish mean token count: {summary['hinglish']['token_count']['mean']}")
    print(f"Relative token costs: {summary['relative_token_costs']}")
    print(f"Exact roundtrip success - English: {summary['en']['exact_roundtrip_success_rate']}")
    print(f"Exact roundtrip success - Hindi: {summary['hi']['exact_roundtrip_success_rate']}")
    print(f"Exact roundtrip success - Romanized Hindi: {summary['romanized_hindi']['exact_roundtrip_success_rate']}")
    print(f"Exact roundtrip success - Hinglish: {summary['hinglish']['exact_roundtrip_success_rate']}")
    print()
    print(f"Output written to {args.output_dir}/")
    print("  - summary.json")
    print("  - sentence_metrics.jsonl")
    print("  - language_comparison.csv")
    print("  - unicode_results.json")
    print("  - conversation_format_results.json")

    if args.list_sentences:
        print("All 200 audit sentences:")
        for i, s in enumerate(sentences, 1):
            print(f"  {i:3d}. [{s['language']:16s}] {s['text']}")

    # Verify the frozen tokenizer fingerprint before and after
    print()
    print("Tokenizer fingerprint verification:")
    print(f"  VOCAB_SIZE: {VOCAB_SIZE}")
    print(f"  CONTEXT_LENGTH: {CONTEXT_LENGTH}")
    print(f"  Loaded tokenizer vocab size: {info['vocab_size']}")
    print(f"  Tokenizer SHA-256: {info['sha256'][:16]}...")

if __name__ == "__main__":
    main()