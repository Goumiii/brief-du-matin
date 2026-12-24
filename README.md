# Brief du matin

Podcast d'actualité, du lundi au vendredi : tech, géopolitique, France, finance.

- `episodes/AAAA-MM-JJ.json` : le texte et les sources d'un épisode. Dans le texte, `# ` annonce un thème et `## ` le titre d'une news.
- `publier.py` : fabrique l'audio, réécoute chaque phrase et met à jour le flux RSS.
- `site/` : l'audio, la couverture et le flux `feed.xml`.

Un nouveau fichier dans `episodes/` suffit : GitHub Actions fait le reste.

Textes écrits par une intelligence artificielle (Claude, développé par Anthropic). Voix de synthèse : Pocket TTS de Kyutai (CC BY 4.0).

Les épisodes sont déposés chaque matin de semaine.
