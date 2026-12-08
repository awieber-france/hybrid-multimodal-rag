from cli.lib.gemini_utils import llm_connection
from cli.lib.hybrid_search import enhance_spell, llm_response

def test_enhance_spell_typo():
    query = "Hapy family movie wit hrobots"
    result = enhance_spell(query, "spell")
    assert "happy family movie with robots" in str.lower(result)

def test_enhance_spell_meaning():
    query = "A bright read carpet"
    result = enhance_spell(query, "spell")
    assert "bright red carpet" in str.lower(result)

def test_enhance_spell_no_typo():
    query = "Happy family movie with robots"
    result = enhance_spell(query, "spell")
    assert "happy family movie with robots" in str.lower(result)