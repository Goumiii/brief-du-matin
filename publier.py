"""Fabrique l'audio des nouveaux épisodes et le flux RSS.
Usage : python publier.py"""
import html
import json
import re
import unicodedata
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from email.utils import format_datetime
from pathlib import Path
from xml.sax.saxutils import escape

RACINE = Path(__file__).parent
SITE = RACINE / 'site'
URL = 'https://goumiii.github.io/brief-du-matin'
NOM = 'Brief du matin'
MAIL = 'morningbrief.podcast@gmail.com'
RESUME = ("Chaque matin de semaine, l'essentiel de la tech, de la géopolitique, de la France et de la finance "
          "en quelques minutes. Podcast écrit et lu par une intelligence artificielle.")
VOIX = 'Voix de synthèse : Pocket TTS de Kyutai (licence CC BY 4.0).'
DEBIT = 96  # kbit/s

# Noms que la voix lit mal, écrits comme ils se prononcent.
PRONONCIATION = {
    'ByteDance': 'Baïte Dance', 'Tencent': 'Tènne-sente', 'METR': 'Mètre', 'Anthropic': 'Anthropique',
    'Insee': 'inssé', 'Hyundai': 'Yundaï', 'Pollard': 'Pollarde',
}
PAUSE_PHRASE, PAUSE_TITRE, PAUSE_SUJET = 0.08, 0.35, 0.4  # secondes
SEUIL, ESSAIS = 0.96, 4  # ressemblance voulue entre le texte et ce qu'on entend


def en_lettres(texte):
    """Écrit les nombres en toutes lettres, pour que la voix ne se trompe pas."""
    from num2words import num2words

    mots = lambda n: num2words(int(n), lang='fr')
    texte = texte.replace('’', "'").replace('\u202f', ' ').replace('\xa0', ' ')
    texte = re.sub(r'\b1er\b', 'premier', texte)
    texte = re.sub(r'\b49\.3\b', 'quarante-neuf trois', texte)
    texte = re.sub(r'(\d) (?=\d{3}\b)', r'\1', texte)
    texte = re.sub(r'\s*%', ' pour cent', texte)
    texte = re.sub(r'(\d+)[,.](\d+)', lambda m: f'{mots(m[1])} virgule ' + 'zéro ' * (len(m[2]) - len(m[2].lstrip('0'))) + (mots(m[2]) if m[2].strip('0') else ''), texte)
    texte = re.sub(r'\d+', lambda m: mots(m[0]), texte)
    return texte


def a_dire(texte):
    for ecrit, dit in PRONONCIATION.items():
        texte = re.sub(rf'\b{re.escape(ecrit)}\b', dit, texte)
    return texte


def phrases(paragraphe):
    """Découpe en phrases ; les très courtes sont collées à la suivante."""
    sortie = []
    for p in re.split(r'(?<=[.!?])\s+', paragraphe.strip()):
        if sortie and len(sortie[-1]) < 40:
            sortie[-1] += ' ' + p
        else:
            sortie.append(p)
    return sortie


def ressemblance(attendu, entendu):
    """De 0 à 1, sans tenir compte des accents, de la ponctuation ni des chiffres écrits en lettres."""
    def simple(t):
        t = unicodedata.normalize('NFD', en_lettres(t).lower())
        return re.sub(r'[^a-z]+', '', ''.join(x for x in t if not unicodedata.combining(x)))
    return SequenceMatcher(None, simple(attendu), simple(entendu), autojunk=False).ratio()


class Lecteur:
    """Lit une phrase, la réécoute avec un logiciel de transcription et la refait si besoin."""

    def __init__(self):
        from faster_whisper import WhisperModel
        from pocket_tts import TTSModel

        self.modele = TTSModel.load_model(language='french_24l')
        self.voix = self.modele.get_state_for_audio_prompt('estelle')
        self.oreille = WhisperModel('small', device='cpu', compute_type='int8')
        self.hz = self.modele.sample_rate

    def dire(self, phrase):
        import numpy as np
        from scipy.signal import resample_poly

        meilleur, note = None, -1
        for _ in range(ESSAIS):
            son = self.modele.generate_audio(self.voix, a_dire(phrase)).numpy().astype(np.float32)
            ecoute = resample_poly(son, 16000, self.hz).astype(np.float32)
            entendu = ' '.join(s.text for s in self.oreille.transcribe(ecoute, language='fr', beam_size=3)[0])
            n = ressemblance(phrase, entendu)
            if n > note:
                meilleur, note, texte = son, n, entendu
            if n >= SEUIL:
                break
        if note < SEUIL:
            print(f'À vérifier ({note:.2f}) : {phrase} -> {texte.strip()}', flush=True)
        return meilleur


def lire_episode(chemin):
    """Charge un épisode et refuse tout ce qui casserait le flux."""
    e = json.loads(chemin.read_text(encoding='utf-8'))
    if e['date'] != chemin.stem:
        raise ValueError(f'{chemin.name} : la date ne correspond pas au nom du fichier')
    date.fromisoformat(e['date'])
    if not e['titre'].strip() or not 200 <= len(e['texte'].split()) <= 1200:
        raise ValueError(f'{chemin.name} : titre vide ou texte trop court ou trop long')
    for s in e['sources']:
        if not re.match(r'https://[^\s"<>]+$', s['url']):
            raise ValueError(f"{chemin.name} : adresse refusée {s['url']}")
    return e


def signal(hz, notes):
    """Petit carillon doux : une suite de notes (fréquence, début en secondes)."""
    import numpy as np

    son = np.zeros(int(hz * (notes[-1][1] + 0.7)), dtype=np.float32)
    for frequence, debut in notes:
        t = np.arange(int(hz * 0.7)) / hz
        note = (np.sin(2 * np.pi * frequence * t) + 0.25 * np.sin(4 * np.pi * frequence * t)) * np.exp(-7 * t)
        note *= np.minimum(t / 0.008, 1) * np.minimum((0.7 - t) / 0.05, 1)
        i = int(hz * debut)
        son[i:i + len(note)] += note.astype(np.float32)
    return son * 0.2 / np.abs(son).max()


def fabriquer_audio(texte, lecteur, sortie):
    import lameenc
    import numpy as np

    hz = lecteur.hz
    silence = lambda s: np.zeros(int(hz * s), dtype=np.float32)
    morceaux = [silence(0.2)]
    for sujet in re.split(r'\n\s*\n', en_lettres(texte).strip()):
        for paragraphe in filter(str.strip, sujet.split('\n')):
            # « # » annonce un thème, « ## » le titre d'une news.
            if paragraphe.startswith('#'):
                theme = not paragraphe.startswith('##')
                notes = [(523.25, 0), (659.25, 0.13), (783.99, 0.26)] if theme else [(659.25, 0)]
                parole = lecteur.dire(paragraphe.lstrip('# '))
                morceaux += [signal(hz, notes), parole, silence(PAUSE_TITRE)]
                continue
            for phrase in phrases(paragraphe):
                morceaux += [lecteur.dire(phrase), silence(PAUSE_PHRASE)]
        morceaux.append(silence(PAUSE_SUJET))
    son = np.concatenate(morceaux)
    son *= 0.89 / np.abs(son).max()
    mp3 = lameenc.Encoder()
    mp3.set_bit_rate(DEBIT)
    mp3.set_in_sample_rate(hz)
    mp3.set_out_sample_rate(44100)
    mp3.set_channels(1)
    mp3.set_quality(2)
    donnees = mp3.encode((son * 32767).astype(np.int16).tobytes()) + mp3.flush()
    provisoire = sortie.with_suffix('.tmp')
    provisoire.write_bytes(donnees)
    provisoire.replace(sortie)


def description(e):
    liens = ''.join(f'<li><a href="{html.escape(s["url"])}">{html.escape(s["titre"])}</a></li>' for s in e['sources'])
    return (f'<p>{html.escape(e["resume"])}</p><p>Pour aller plus loin :</p><ul>{liens}</ul>'
            f'<p>Épisode écrit par une intelligence artificielle (Claude, développé par Anthropic) et lu par une voix de synthèse. {VOIX}</p>')


def flux(episodes):
    items = []
    for e in episodes:
        taille = (SITE / 'audio' / f"{e['date']}.mp3").stat().st_size
        a, m, j = map(int, e['date'].split('-'))
        quand = format_datetime(datetime(a, m, j, 5, 0, tzinfo=timezone.utc))
        items.append(f"""<item>
<title>{escape(e['titre'])}</title>
<description><![CDATA[{description(e).replace(']]>', ']]&gt;')}]]></description>
<pubDate>{quand}</pubDate>
<guid isPermaLink="false">brief-du-matin-{e['date']}</guid>
<enclosure url="{URL}/audio/{e['date']}.mp3" length="{taille}" type="audio/mpeg"/>
<itunes:duration>{round(taille * 8 / (DEBIT * 1000))}</itunes:duration>
<itunes:explicit>false</itunes:explicit>
</item>""")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" xmlns:atom="http://www.w3.org/2005/Atom">
<channel>
<title>{NOM}</title>
<link>https://github.com/Goumiii/brief-du-matin</link>
<atom:link href="{URL}/feed.xml" rel="self" type="application/rss+xml"/>
<language>fr</language>
<description>{escape(RESUME)}</description>
<itunes:author>{NOM}</itunes:author>
<itunes:owner><itunes:name>{NOM}</itunes:name><itunes:email>{MAIL}</itunes:email></itunes:owner>
<itunes:image href="{URL}/couverture.jpg"/>
<itunes:category text="News"><itunes:category text="Daily News"/></itunes:category>
<itunes:explicit>false</itunes:explicit>
<itunes:type>episodic</itunes:type>
{chr(10).join(items)}
</channel>
</rss>
"""


def main():
    episodes = sorted((lire_episode(p) for p in (RACINE / 'episodes').glob('*.json')), key=lambda e: e['date'], reverse=True)
    (SITE / 'audio').mkdir(parents=True, exist_ok=True)
    a_faire = [e for e in episodes if not (SITE / 'audio' / f"{e['date']}.mp3").exists()]
    if a_faire:
        lecteur = Lecteur()
        for e in a_faire:
            fabriquer_audio(e['texte'], lecteur, SITE / 'audio' / f"{e['date']}.mp3")
    (SITE / 'feed.xml').write_text(flux(episodes), encoding='utf-8')
    print(f'{len(episodes)} épisode(s), {len(a_faire)} nouveau(x)')


if __name__ == '__main__':
    main()
