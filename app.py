
import os
import re
import traceback

import gradio as gr

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from src.translate import translate


# ==========================================
# 1. FONCTION DE TRADUCTION
# ==========================================

DIRECTION_MAP = {
    "Fon vers Français": "fon2fr",
}

MAX_CHARS = 1500
MAX_SENTENCES = 12


def split_sentences(text):
    """Split text into sentences because the model was trained on single sentences."""
    parts = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            parts.extend(
                part.strip()
                for part in re.split(r"(?<=[.!?…])\s+", line)
                if part.strip()
            )
    return parts


def traduire(texte, direction):
    if not texte or not texte.strip():
        return "Veuillez saisir un texte à traduire."

    if direction not in DIRECTION_MAP:
        return "Ce sens de traduction n'est pas encore disponible. Choisissez Fon vers Français."

    if len(texte) > MAX_CHARS:
        return f"Le texte est trop long ({len(texte)} caractères). Limite : {MAX_CHARS} caractères."

    sentences = split_sentences(texte)
    note = ""
    if len(sentences) > MAX_SENTENCES:
        sentences = sentences[:MAX_SENTENCES]
        note = f"\n\n(Seules les {MAX_SENTENCES} premières phrases ont été traduites.)"

    try:
        results = [translate(sentence, DIRECTION_MAP[direction]) for sentence in sentences]
    except Exception:
        traceback.print_exc()
        return "Une erreur est survenue pendant la traduction. Réessayez avec une phrase plus courte."

    return " ".join(results) + note


# ==========================================
# 2. PERSONNALISATION DES COULEURS
# ==========================================

css = """

/* Arrière-plan général */
body {
    background-color: #F7F3E9 !important;
}

/* Conteneur principal */
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
    background-color: #F7F3E9 !important;
}

/* En-tête */
.header {
    text-align: center;
    padding: 35px 15px 25px 15px;
}

.header h1 {
    color: #173F35;
    font-size: 36px;
    font-weight: 800;
}

.header p {
    color: #6B756F;
    font-size: 16px;
}

/* Petit accent doré */
.gold-line {
    width: 90px;
    height: 4px;
    background-color: #D99A38;
    border-radius: 10px;
    margin: 15px auto;
}

/* Titres des sections */
.section-title {
    color: #173F35;
    font-weight: bold;
}

/* Cartes */
.card {
    background-color: #FFFFFF;
    border: 1px solid #E6E0D3;
    border-radius: 16px;
    padding: 18px;
}

/* Zones de texte */
textarea {
    background-color: #FFFFFF !important;
    border-radius: 10px !important;
}

/* Boutons */
button.primary {
    background-color: #173F35 !important;
    color: #FFFFFF !important;
    border: 1px solid #173F35 !important;
    border-radius: 10px !important;
    font-weight: bold !important;
}

/* Effet au survol du bouton */
button.primary:hover {
    background-color: #D99A38 !important;
    border-color: #D99A38 !important;
    color: #173F35 !important;
}

/* Bas de page */
.footer {
    text-align: center;
    color: #6B756F;
    padding: 25px;
    font-size: 13px;
}

"""


# ==========================================
# 3. CRÉATION DE L'INTERFACE
# ==========================================

with gr.Blocks(

    title="Traducteur Fon-Français",

    theme=gr.themes.Soft(
        primary_hue="green",
        secondary_hue="amber",
        neutral_hue="stone"
    ),

    css=css

) as demo:


    # En-tête de l'application

    gr.HTML("""
        <div class="header">

            <h1>Traducteur Fon - Français</h1>

            <div class="gold-line"></div>

            <p>
                La langue, un pont entre les cultures.
            </p>

        </div>
    """)


    # Zone principale

    with gr.Row():

        # Colonne de saisie

        with gr.Column():

            gr.Markdown(
                "### Votre texte",
                elem_classes="section-title"
            )

            direction = gr.Radio(

                choices=[
                    "Fon vers Français",
                    "Français vers Fon"
                ],

                value="Fon vers Français",

                label="Sens de traduction"

            )

            texte = gr.Textbox(

                label="Texte à traduire",

                placeholder="Écrivez votre phrase ici...",

                lines=6

            )

            bouton = gr.Button(

                "Traduire",

                variant="primary"

            )


        # Colonne du résultat

        with gr.Column():

            gr.Markdown(
                "### Résultat de la traduction",
                elem_classes="section-title"
            )

            resultat = gr.Textbox(

                label="Traduction obtenue",

                placeholder="Votre traduction apparaîtra ici...",

                lines=6,

                interactive=False

            )


    # Exemples

    gr.Markdown("### Essayez avec ces exemples")

    gr.Examples(

        examples=[

            ["Fon vers Français", "Wǔ kú mi tàwùn."],

            ["Fon vers Français", "É nyí yaya ǎ."],

            ["Fon vers Français", "Yě ɖɔ gbɔn fíbì."]

        ],

        inputs=[direction, texte]

    )


    # Connexion du bouton à la fonction

    bouton.click(

        fn=traduire,

        inputs=[texte, direction],

        outputs=resultat

    )


    # Pied de page

    gr.HTML("""
        <div class="footer">

            <div class="gold-line"></div>

            Projet de traduction automatique Fon - Français

        </div>
    """)


# Load the model once at startup, so the first click is not slow
try:
    translate("Wǔ kú mi tàwùn.", "fon2fr")
    print("Model loaded.")
except Exception:
    traceback.print_exc()
    print("WARNING: the model could not be loaded. Check models/best.pt, tokenizer/ and src/ (see README).")


# ==========================================
# 4. LANCEMENT DE L'APPLICATION
# ==========================================

demo.launch()
