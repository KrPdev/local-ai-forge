# Tutoriel

Aucune connaissance en apprentissage automatique n'est nécessaire. Chaque partie peut être la dernière.

*In English: [TUTORIAL.md](TUTORIAL.md)*

## 1. La simulation, une minute

1. Installez [Python 3.11 ou plus récent](https://www.python.org/downloads/). Sous Windows, cochez **Add python.exe to PATH**.
2. Lancez `start.cmd` (Windows) ou `./start.sh`. Une fenêtre reste ouverte : c'est l'application. Votre navigateur affiche l'interface.
3. Cliquez sur **Lancer la simulation**.

Vous êtes dans un projet. Les sept signes du haut sont ses étapes. Un signe est poinçonné une fois l'étape vérifiée, et le motif intérieur vient de
l'empreinte de son contenu : changez un réglage, et le motif sera différent.

![Les étapes d'un projet](images/training-fr.jpg)

4. **Préflight** : cliquez sur **Mesurer maintenant**, puis sur **Continuer avec l'entraînement**.
5. **Entraînement** : cliquez sur **Démarrer l'entraînement**. Regardez les deux courbes. La perte d'entraînement chute, pas celle de validation. Le
   jouet mémorise ses exemples plus qu'il ne les comprend. Les vrais modèles font pareil quand il y a trop peu d'exemples.
6. **Évaluation** : lancez-la, puis lisez le verdict. *Progrès démontré, avec des régressions* : le gain dépasse l'objectif et ne vient
   probablement pas du hasard, mais le jouet affirme trop souvent de fausses preuves.
7. Regardez **Règles écrites à la main** dans le graphique. Moins de quatre-vingts lignes de code, sans aucun modèle, en trouvent 21 sur 72. Vérifiez toujours
   que votre modèle fait mieux avant de le livrer.
8. **Export** : un autre processus recharge les fichiers et doit écrire le même texte.

Rien n'a été téléchargé, et le modèle était un jouet. Ce que vous avez appris, c'est le parcours.

## 2. Les vraies bibliothèques, un minuscule modèle, environ dix minutes après le téléchargement

Cette partie utilise pour de vrai PyTorch, Transformers, PEFT et TRL, sur votre processeur.

1. Dans le panneau de droite, sous **Environnements d'entraînement**, cliquez sur **Installer** à côté de Processeur. La taille exacte s'affiche d'abord.
2. Allez dans **Modèles**, cliquez sur **Créer un micro-modèle** et choisissez le jeu Forge Diagnostic. Un réseau d'environ un million de poids est
   créé et apprend la forme des réponses. Il faut trois à cinq minutes.
3. Revenez aux **Projets**, créez un projet, puis choisissez les données et ce micro-modèle.
4. Dans **Préflight**, utilisez **Répéter trois étapes**. À côté de l'estimation apparaissent des valeurs mesurées : secondes par étape et pic de mémoire.
5. Entraînez, évaluez et exportez comme avant.

Attendez-vous au verdict *Progrès non démontré*, avec presque aucune réponse juste. Un réseau d'un million de poids ne peut pas comprendre ces questions, et
le rapport le dit. Ce que cette partie prouve est écrit sous l'entraînement : gradients, adaptateur modifié, modèle de base intact, fichier enregistré identique,
rechargé et capable d'écrire.

## 3. Un vrai modèle

Il faut une carte NVIDIA. Testé une fois, avec une RTX 4060 de 8 Go sous Windows : l'entraînement a occupé 2 Go de mémoire graphique pendant cinq minutes,
l'évaluation a duré dix-huit minutes. Windows doit aussi pouvoir promettre environ 6 Go de mémoire ordinaire : fermez quelques programmes si le préflight proteste.

1. Fermez les programmes qui utilisent la carte graphique. Le panneau de droite montre ce qui est libre.
2. Installez l'environnement **Carte graphique NVIDIA**.
3. Dans **Modèles**, comparez les besoins du catalogue avec votre mémoire libre, puis téléchargez Qwen2.5-0.5B-Instruct.
4. Répétez toujours avant d'entraîner. Si le pic est proche de ce qui est libre, raccourcissez le contexte ou choisissez QLoRA.

## 4. Vos propres données

Une bonne première tâche est étroite et vérifiable : classer, extraire, répondre dans un format fixe. Deux cents exemples variés valent mieux que deux mille
copies de la même phrase.

1. Préparez un fichier CSV avec une question, la réponse attendue et, si possible, une colonne qui nomme la situation :

   ```
   question,reponse,sujet
   "La facture montre deux montants, lequel est dû ?","Le total toutes taxes comprises.",total-facture
   ```

2. Dans **Données**, importez-le. Vérifiez les colonnes, puis réglez chaque point : répétitions, contradictions, identifiants secrets, données personnelles.
3. Regardez la **Répartition**. La colonne de la situation est le choix le plus important de tous. Si dix exemples viennent de la même situation, ils doivent
   être du même côté, sinon le test mesure la mémoire.
4. Indiquez la source et la licence, puis scellez. Des données scellées ne changent plus : deux entraînements deviennent comparables.
5. Choisissez les critères de réussite dans le préflight, avant d'entraîner. Demandez-vous quel gain vous ferait utiliser ce modèle.

## Quand le verdict déçoit

C'est le résultat le plus fréquent, et il est utile.

| Ce que vous voyez | Ce qui aide en général |
|---|---|
| La perte d'entraînement baisse, pas la validation | Des situations plus variées, moins de passages |
| Aucune des deux ne baisse | Un taux d'apprentissage plus haut, une vérification des colonnes et de quelques exemples |
| Le gain est réel mais l'intervalle contient zéro | Plus de familles de test, pour que le hasard pèse moins |
| Le prompt soigné fait aussi bien | Utilisez le prompt, il coûte moins cher |
| La culture générale baisse | Un rang ou un taux d'apprentissage plus bas |

N'essayez pas vingt recettes pour garder le meilleur score : avec assez d'essais, c'est le hasard qui gagne. Le rapport compte combien de fois un jeu de
test a servi, et vous prévient.
