from src.translate import french_punct, normalize_punct


def test_normalize_punct_source_fon():
    assert normalize_punct("Có ɔ́‚ ɖo Mali‚ kp‘acɛ « x »") == "Có ɔ́, ɖo Mali, kp'acɛ \" x \""


def test_french_punct_apostrophes_et_guillemets():
    assert french_punct("C'est ce qu'ils ont dit.") == "C’est ce qu’ils ont dit."
    assert french_punct('Il parle des "trois zéros" ici.') == "Il parle des « trois zéros » ici."
    assert french_punct('" Nous avons reçu.') == "« Nous avons reçu."


def test_french_punct_unk_du_premier_modele():
    # apostrophe : <unk> collé entre deux lettres ; guillemet sinon
    assert french_punct("l<unk>objectif des <unk>trois zéros<unk> d<unk>ici") == "l’objectif des « trois zéros » d’ici"
