# Local AI Forge

**Savoir ce qui tient. Entraîner chez soi. Prouver ce qui a progressé.**

Local AI Forge spécialise un petit modèle de langage sur votre propre ordinateur, puis vous dit s'il a vraiment progressé. Il estime ce qui
tient dans votre mémoire, entraîne un petit adaptateur LoRA sans toucher au modèle d'origine, compare avant et après sur des exemples que le
modèle n'a jamais vus, et exporte l'adaptateur avec ses mesures, sa recette et les empreintes de tout ce qui a servi à le faire.

*Read in English: [README.md](README.md)*

![Évaluation de Qwen2.5-0.5B sur une RTX 4060 : verdict, intervalle et critères](docs/images/evaluation-fr.jpg)

> **Version candidate 0.1.0rc1.** Tout le parcours fonctionne avec un modèle publié sur deux cartes graphiques : une RTX 4060 sous Windows et une Tesla T4 sous
> Linux. Un seul modèle et une seule tâche ont été essayés. Voir [ce qui est prouvé](#ce-qui-est-prouvé), et ce qui ne l'est pas.

## L'essayer en une minute

Il faut [Python 3.11 ou plus récent](https://www.python.org/downloads/). Rien d'autre n'est installé, rien n'est téléchargé.

| Système | À faire |
|---|---|
| Windows | Double-cliquer sur `start.cmd` |
| Linux, macOS, WSL | `./start.sh` |

Votre navigateur s'ouvre. Choisissez **Lancer la simulation** et suivez les sept étapes. Le modèle est un jouet qui fonctionne sans modèle de
langage : ses scores sont réellement calculés, mais ils ne disent rien des modèles de langage. Dans un terminal, `start.cmd demo` fait la même
chose et affiche le résultat.

Lisez ensuite le [tutoriel](docs/TUTORIAL.fr.md).

## Le parcours

| Étape | Ce qui se passe |
|---|---|
| Projet | Les réglages, et l'historique de chaque essai, y compris ceux qui ont échoué |
| Données | Import de JSONL, JSON, CSV ou TSV. Les répétitions, contradictions, identifiants secrets et données personnelles sont montrés et attendent votre décision. Les familles restent d'un seul côté de la répartition, et les fuites sont cherchées séparément. Le résultat est scellé et reçoit une empreinte. |
| Modèle | Révision exacte, licence, taille et besoin en mémoire avant tout téléchargement. Les dossiers locaux sont examinés sans exécuter leur code. |
| Préflight | Le besoin (estimé) à côté de ce qui est libre (mesuré), y compris la mémoire que Windows peut encore réserver. Trois étapes de répétition donnent les vraies valeurs. |
| Entraînement | LoRA ou QLoRA dans un processus séparé. Vraies pertes, points de reprise scellés, arrêt propre, reprise. Sans preuve, pas de succès. |
| Évaluation | Modèle de base, prompt soigné, adaptateur, exemple d'entraînement voisin et règles écrites à la main sur les mêmes questions inédites, avec un intervalle et des critères fixés avant l'entraînement |
| Export | Adaptateur en safetensors, modèle de base exact, recette, versions, résultats. Vérifié seulement après qu'un autre processus l'a rechargé et a écrit le même texte. |

## Trois niveaux de preuve

L'application écrit l'une de ces étiquettes sur chaque résultat. Un adaptateur envoyé par quelqu'un montre ce que cette personne a écrit : ses
fichiers sont contrôlés, pas ses scores.

- **SIMULATION** : un jouet, pour apprendre le parcours. Hors ligne, en quelques secondes.
- **MICRO** : les vraies bibliothèques sur un minuscule réseau créé sur votre ordinateur. Cela prouve que le parcours fonctionne, pas que le
  résultat est utile.
- **RÉEL** : un modèle publié.

## Ce qui est prouvé

Mesuré le 24 décembre 2026 sur un seul ordinateur : Windows 11, Ryzen 5 5500, 17 Go de mémoire, RTX 4060 de 8,6 Go. Détails dans le
[rapport de tests](docs/reports/test-report-2026-12-24.md) (en anglais).

| Affirmation | État |
|---|---|
| Parcours complet en simulation, Windows et Ubuntu 24.04, même adaptateur au bit près sur les deux | Testé |
| Entraînement LoRA avec Transformers, PEFT et TRL sur processeur, minuscule réseau Qwen2 | Testé |
| Arrêt, reprise et récupération après un plantage, avec le même adaptateur qu'un entraînement ininterrompu : simulation et processeur | Testé |
| Reprise sur la carte graphique après un arrêt brutal | Testé une fois. L'adaptateur est proche, pas identique : deux essais sur une carte diffèrent déjà sans aucun arrêt. |
| Refus des données, modèles, points de reprise et exports abîmés | Testé |
| LoRA avec Qwen2.5-0.5B-Instruct sur une RTX 4060 : téléchargement, entraînement, évaluation, export | Testé une fois |
| QLoRA (4 bits) avec le même modèle | Testé une fois : de 4 à 21 sur 72, deux garde-fous en échec |
| Un gain démontré sur un modèle publié : de 5 à 28, 30 et 30 verdicts justes sur 72 avec trois graines | Tous les intervalles sont au-dessus de +15 points. Une graine sur trois échoue à un garde-fou. |
| La même recette sous Linux avec une Tesla T4 (Google Colab) : de 3 à 27 sur 72 | Testé une fois, un garde-fou en échec |
| Autres cartes NVIDIA | **Non testé** |
| macOS : simulation et serveur de l'interface | 459 tests automatiques réussis sur une machine de GitHub. Jamais essayé par une personne. |
| macOS : entraînement | Non disponible |
| Modèles autres que Qwen2, par exemple de type Llama | **Non testé** |

Le jeu fourni, Forge Diagnostic, contient 284 exemples d'installations d'IA locale en panne. Après cinq minutes d'entraînement, Qwen2.5-0.5B passe de 5 à 28
verdicts justes sur 72, plus qu'un prompt soigné (12) et que des règles écrites à la main (21). Le verdict reste « progrès, avec des régressions » : 5
réponses sur 72 affirment une preuve qui n'existe pas, alors que la limite, fixée avant l'entraînement, était d'une sur vingt. Sur des situations d'un genre
nouveau, les règles écrites à la main restent meilleures (16 contre 13 sur 44). Voilà à quoi ressemble un rapport honnête : meilleur, et pas prêt à servir.

## Vos fichiers

Tout est écrit dans un seul dossier, `.local-ai-forge` dans votre dossier personnel, ou celui que vous donnez avec `--home`. Projets, données, modèles et
exports se suppriment depuis l'interface ou avec `laforge project delete` et les commandes semblables. Pour tout retirer, supprimez ce dossier.

## Limites

- Du texte seulement, en apprentissage supervisé avec LoRA et QLoRA. Pas d'entraînement intégral, pas d'apprentissage par renforcement.
- Avec 8 Go de mémoire graphique, visez des modèles de 0,5 à 1,5 milliard de paramètres. Trois milliards, c'est une expérience ; trente, c'est
  hors de portée.
- Les modèles fusionnés et les fichiers GGUF ne sont pas pris en charge dans cette version.
- Un ordinateur, une personne, une opération à la fois.
- Un adaptateur peut mémoriser ses exemples. Ne partagez pas celui qui a été entraîné sur des données privées.

## Quand un autre outil convient mieux

Nous n'avons pas inventé le fine-tuning, et la plupart des fonctions prises une à une existent ailleurs : voir
[ce qui existe déjà](docs/reports/landscape-2026-12-24.md). [Unsloth](https://github.com/unslothai/unsloth) est conçu pour la vitesse, prend en
charge bien plus de modèles et exporte en GGUF. [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) et
[Axolotl](https://github.com/axolotl-ai-cloud/axolotl) offrent bien plus de méthodes d'entraînement. Local AI Forge répond à une seule question :
a-t-il vraiment progressé, et quelqu'un d'autre peut-il le vérifier ?

## Documentation

[Tutoriel](docs/TUTORIAL.fr.md) et, en anglais : [ligne de commande](docs/CLI.md), [architecture](ARCHITECTURE.md), [sécurité](SECURITY.md),
[contribution](CONTRIBUTING.md), [feuille de route](ROADMAP.md), [rapport de tests](docs/reports/test-report-2026-12-24.md),
[passage de relais](HANDOFF.md).

## Licence

Code : [MIT](LICENSE). Jeu Forge Diagnostic : CC BY 4.0. Polices : SIL OFL 1.1. Les modèles et bibliothèques gardent leur propre licence : voir
[les notices](THIRD_PARTY_NOTICES.md).
