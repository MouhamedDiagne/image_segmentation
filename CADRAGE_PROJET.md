# Document de cadrage — OC Project 8

**Projet :** Traitez les images pour le système embarqué d’une voiture autonome  
**Auteur :** Mouhamadou DIAGNE  
**Version :** 1.0 — 13 décembre 2026  
**Statut :** cadrage initial ; paramètres expérimentaux et calendrier à préciser après examen des données et des ressources de calcul.

## 1. Contexte et objectif

Future Vision Transport conçoit des systèmes embarqués de vision pour les véhicules autonomes. Le système comprend l’acquisition des images, leur traitement, leur segmentation et la prise de décision. Notre intervention porte sur la **segmentation sémantique** : attribuer à chaque pixel d’une image une catégorie afin de fournir au système de décision une représentation de la scène.

Franck, responsable du traitement des images, fournit des données issues de Cityscapes. Laura, responsable du système de décision, souhaite exploiter les prédictions à travers une API simple.

L’objectif est de comparer plusieurs approches, de retenir un modèle justifié par les résultats, puis de proposer une démonstration accessible sur le cloud. Le modèle reçoit une image routière et produit un masque indiquant les catégories prédites à chaque position.

Le projet livre un prototype de segmentation et son dispositif de démonstration. L’intégration dans un véhicule réel, la commande du véhicule et la qualification d’un système de conduite autonome sont hors périmètre. Le contexte embarqué motive toutefois l’examen du temps d’inférence et des ressources nécessaires.

## 2. Exigences du projet

### 2.1. Exigences issues de la mission

| ID | Exigence | Preuve attendue |
| --- | --- | --- |
| EX-01 | Utiliser les images et annotations Cityscapes et travailler sur les **8 catégories principales**. | Inventaire des données, table de correspondance des labels, exemples de masques convertis. |
| EX-02 | Utiliser **Keras**, framework de travail commun de l’équipe, pour les modèles de segmentation développés. | Code des modèles U-Net et procédure d’entraînement en Keras. |
| EX-03 | Fournir les scripts dans un notebook permettant l’exécution du **pipeline complet**, avec une attention particulière au générateur de données. | Notebook documenté : préparation, chargement par lots, entraînement, évaluation et prédiction. |
| EX-04 | Présenter les différentes approches, une synthèse de l’état de l’art et justifier l’architecture retenue. | Comparaison des expériences et argumentaire dans la note technique. |
| EX-05 | Expérimenter l’augmentation des données et présenter son effet sur les résultats. | Comparaison contrôlée avec et sans augmentation, avec écarts mesurés. |
| EX-06 | Développer une API **Flask ou FastAPI** recevant une image et retournant le masque prédit. | API utilisable et documentation de son contrat d’entrée et de sortie. |
| EX-07 | Développer une application **Flask ou Streamlit** consommant l’API. | Sélection d’un identifiant, appel réel à l’API et affichage des résultats. |
| EX-08 | Afficher dans l’application la liste des identifiants disponibles, l’image originale, le masque réel et le masque prédit. | Démonstration complète sur des images annotées réservées à l’évaluation. |
| EX-09 | Déployer l’API et l’application sur le cloud, auprès d’un fournisseur au choix. | Services accessibles et scénario de démonstration vérifié. |
| EX-10 | Produire une note technique d’environ **10 pages**. | Approches, état de l’art, architecture, résultats, augmentation et pistes d’amélioration. |
| EX-11 | Produire un support de **30 diapositives maximum**. | Présentation méthodologique et résultats, prévue pour 20 minutes ± 5 minutes. |
| EX-12 | Prévoir l’enregistrement de la démonstration en production pendant la soutenance et respecter les consignes de remise. | Démonstration préparée, fichiers nommés conformément aux consignes et regroupés en ZIP. |

Les consignes transmises ne fixent ni seuil minimal de mIoU ni limite chiffrée de latence. Aucun résultat cible ne sera présenté comme une obligation officielle sans source supplémentaire. La grille d’évaluation détaillée reste à vérifier lorsqu’elle sera disponible.

### 2.2. Choix expérimentaux retenus pour notre projet

Le benchmark suivra la progression suggérée : **DINOv2 figé + régression logistique → U-Net simple → U-Net avec encodeur préentraîné → augmentation des données en entrée d’un U-Net**.

| ID | Configuration | Objectif de la comparaison |
| --- | --- | --- |
| B0 | DINOv2 préentraîné et figé + régression logistique multiclasse sur des caractéristiques spatiales. | Établir une baseline avec une tête de classification simple, sans réentraîner l’extracteur. |
| B1 | U-Net avec encodeur initialisé aléatoirement, sans augmentation. | Établir la référence de segmentation entraînée de bout en bout en Keras. |
| B2 | U-Net avec un encodeur préentraîné **VGG16 ou ResNet**, sans augmentation. | Étudier l’intérêt de la variante utilisant un encodeur préentraîné. |
| B3 | Même configuration que B1, avec augmentation des données d’entraînement. | Isoler l’effet de l’augmentation sur le U-Net simple. |
| B4 | Même configuration que B2, avec augmentation. | Mesurer l’effet de l’augmentation sur la variante préentraînée ; expérience complémentaire selon les ressources. |

Au moins un encodeur parmi VGG16 et ResNet sera essayé dans B2. La comparaison des deux est une extension possible. B2 change potentiellement à la fois l’architecture de l’encodeur et son initialisation : son écart avec B1 mesure donc l’effet de la variante complète. Pour attribuer un gain au seul préentraînement, il faudra comparer le même encodeur avec poids aléatoires et poids préentraînés.

**Précision sur B0.** Une représentation globale unique de l’image ne suffit pas à produire une segmentation. La baseline utilisera les caractéristiques des patches de DINOv2, auxquelles une régression logistique attribuera des catégories. La méthode d’association entre patches et annotations, puis de reconstruction à la résolution d’évaluation, sera documentée. DINOv2 restera figé. La simplicité concerne la tête entraînée ; le coût de l’extracteur sera inclus dans les mesures d’inférence. Cette construction est notre adaptation expérimentale des caractéristiques spatiales décrites dans la documentation DINOv2 [R1].

**Compatibilité avec Keras.** L’implémentation officielle de DINOv2 repose sur PyTorch [R2]. Le cadrage conserve cette baseline demandée et maintient les U-Net en Keras. L’étape de préparation devra arrêter une solution compatible avec le cadre pédagogique : extraction séparée des caractéristiques ou implémentation compatible vérifiée. L’utilisation éventuelle d’un outil externe pour la baseline et son admissibilité comme modèle final devront être explicitées ; une conformité intégrale à Keras ne peut pas être présumée.

## 3. Données et pipeline

### 3.1. Préparation des annotations

La nomenclature officielle distingue les huit groupes suivants [R3]. La correspondance complète sera construite à partir des identifiants des annotations, puis vérifiée visuellement.

| Identifiant de catégorie | Groupe | Signification |
| --- | --- | --- |
| 0 | void | Zones non renseignées ou regroupées dans la catégorie résiduelle. |
| 1 | flat | Surfaces de circulation et autres surfaces planes. |
| 2 | construction | Bâtiments, murs et autres constructions. |
| 3 | object | Poteaux, feux, panneaux et autres objets de cette catégorie. |
| 4 | nature | Végétation et terrain. |
| 5 | sky | Ciel. |
| 6 | human | Personnes et usagers associés à cette catégorie. |
| 7 | vehicle | Véhicules. |

Les identifiants de labels, les identifiants d’entraînement et les identifiants de catégories sont distincts. La catégorie `void` et les pixels marqués comme ignorés dans le protocole officiel doivent faire l’objet d’une règle explicite [R3].

**Proposition de protocole interne :** conserver les huit catégories en sortie et rapporter une mIoU sur ces huit catégories, avec une analyse complémentaire hors `void`. La politique exacte pour les pixels exclus, les catégories absentes et la fonction de perte sera figée avant le benchmark. Les résultats de ce regroupement ne seront pas présentés comme directement comparables au benchmark officiel Cityscapes.

### 3.2. Séparation et qualité des données

- Vérifier les archives disponibles, leur intégrité et la présence des images RGB et des annotations exploitables.
- Apparier chaque image et son masque par un identifiant stable ; relever les fichiers absents ou illisibles.
- Fixer des ensembles d’entraînement, de validation et de test annoté au moyen de listes sauvegardées. Éviter qu’une même séquence ou des images très proches soient réparties entre ces ensembles.
- Déterminer cette séparation après inspection des annotations effectivement accessibles. Ne pas supposer que le lot nommé « test » contient des masques utilisables localement.
- Réserver le test à l’évaluation finale, après sélection du modèle sur la validation. La consultation des exemples de démonstration du test intervient après cette sélection.
- Examiner la répartition des catégories et les petits objets pour interpréter les erreurs et un éventuel déséquilibre.

### 3.3. Chargement et augmentation

Le pipeline chargera les images et masques par lots, avec une résolution, un prétraitement et une taille de lot documentés. Le redimensionnement des masques préservera les identifiants de catégories, notamment par interpolation au plus proche voisin.

Les augmentations seront appliquées **pendant l’entraînement, en amont du modèle**. Les transformations géométriques seront synchronisées entre image et masque. Les transformations de couleur ou de luminosité concerneront uniquement l’image. Les valeurs créées dans les bordures seront traitées selon la politique de labels arrêtée. Les ensembles de validation et de test conserveront un prétraitement déterministe, sans augmentation aléatoire.

Un contrôle visuel des lots précédera les entraînements complets. Le pipeline permettra un essai rapide sur un petit sous-ensemble, puis l’exécution des expériences prévues.

## 4. Protocole de benchmark et sélection

### 4.1. Conditions de comparaison

Toutes les configurations seront évaluées sur les mêmes images, la même résolution d’évaluation et la même politique de catégories. Les différences nécessaires de résolution d’entrée ou de normalisation seront consignées. Pour DINOv2, l’adaptation de taille et le retour à la grille d’évaluation devront préserver l’alignement image–masque.

Chaque expérience conservera : identifiant, configuration, données utilisées, poids préentraînés éventuels, graines aléatoires, versions des dépendances, matériel, budget de calcul, durée, métriques et artefacts sauvegardés. Le sous-échantillonnage éventuel des patches pour entraîner la régression logistique sera reproductible et limité à l’entraînement.

Les comparaisons B1/B3 et, si réalisée, B2/B4 garderont le même protocole et des budgets comparables pour isoler l’effet de l’augmentation. Aucun gain ne sera présumé : un écart nul ou négatif sera également rapporté et analysé. Les expériences qui changent plusieurs facteurs seront décrites comme telles.

### 4.2. Indicateurs

| Dimension | Indicateurs et règles |
| --- | --- |
| Qualité principale | mIoU sur le jeu de validation, calculée à partir d’une matrice de confusion agrégée ; politique sur `void` et catégories absentes explicitée. |
| Qualité par catégorie | IoU de chaque catégorie, attention portée aux humains, véhicules et objets peu représentés. |
| Indicateurs complémentaires | Dice et précision globale des pixels si utiles à l’analyse ; ils ne remplacent pas la mIoU. |
| Analyse qualitative | Images, masques réels et prédits, frontières, petits objets, principales confusions et cas d’échec. |
| Coût d’entraînement | Durée d’extraction des caractéristiques et d’entraînement de la tête pour B0 ; durée d’entraînement pour les U-Net ; matériel et mémoire utilisés. |
| Coût d’inférence | Latence médiane et percentile 95 après préchauffage, sur un même matériel quand possible ; coût complet de B0 incluant DINOv2. |
| Déploiement | Taille des artefacts, mémoire nécessaire, temps de chargement et latence complète de l’API, mesurés séparément. |

Le nombre d’images chronométrées et les conditions de mesure seront conservés avec les résultats. Si les ressources le permettent, les configurations finalistes seront répétées avec plusieurs graines pour apprécier la variabilité.

### 4.3. Règle de sélection

La meilleure mIoU de validation constituera le critère principal parmi les modèles compatibles avec les exigences et déployables dans les ressources disponibles. À résultats proches, la latence, la mémoire, la taille et la simplicité d’exploitation guideront le choix ; une préférence pour un modèle moins précis sera justifiée explicitement.

La baseline DINOv2 restera dans le tableau comparatif même si sa compatibilité pédagogique limite son admissibilité au déploiement final. Le modèle sélectionné sera évalué sur le test réservé sans relancer la sélection à partir de ces résultats.

## 5. API et interface

### 5.1. Contrat fonctionnel de l’API

L’API recevra une image RGB encodée dans un format accepté, appliquera le prétraitement associé au modèle et retournera un masque de catégories exploitable. Le format de réponse exact sera arrêté lors de la conception : masque PNG à identifiants et métadonnées associées, ou représentation équivalente documentée. Une visualisation colorée pourra compléter le masque de catégories.

Le contrat précisera les formats et tailles acceptés, les dimensions de sortie, la correspondance des identifiants et les erreurs possibles. Une politique de retour aux dimensions de l’image d’entrée sera documentée. Les entrées vides, illisibles ou non prises en charge donneront une réponse contrôlée. Le masque réel ne sera pas requis pour effectuer une prédiction.

Le modèle et les paramètres de prétraitement seront chargés de façon cohérente. Un même exemple devra produire un résultat cohérent depuis le notebook, le modèle rechargé et l’API.

### 5.2. Parcours de démonstration

1. L’utilisateur consulte la liste des identifiants d’images disponibles.
2. Il sélectionne un identifiant ; l’application retrouve l’image et son masque réel.
3. Il déclenche la segmentation ; l’application transmet l’image à l’API.
4. L’application affiche côte à côte l’image originale, le masque réel et le masque prédit, avec une légende commune.
5. L’application indique clairement une erreur de communication ou une prédiction indisponible.

Le frontend utilise la réponse effective de l’API. L’ajout d’un téléversement d’image personnelle est une extension facultative ; ce parcours ne disposerait pas nécessairement d’un masque réel.

Les technologies autorisées sont Flask ou FastAPI pour l’API et Flask ou Streamlit pour l’application. Le choix définitif, le fournisseur cloud et les ressources seront arrêtés avant le déploiement, selon la facilité d’exploitation et le budget.

## 6. Critères de réussite

| ID | Critère de réussite | Vérification |
| --- | --- | --- |
| CR-01 | Les données sont exploitables et le regroupement en huit catégories est explicite. | Inventaire, contrôles de correspondance et exemples image–masque. |
| CR-02 | Les lots d’entraînement préservent les catégories et l’alignement image–masque. | Inspection avant/après prétraitement et augmentation. |
| CR-03 | B0, B1, B2 et B3 sont exécutés et comparés avec un protocole documenté. | Tableau de benchmark, configurations et résultats sauvegardés ; B4 identifié séparément s’il est réalisé. |
| CR-04 | L’effet de l’augmentation est quantifié à configuration comparable. | Écart de mIoU et d’IoU par catégorie, avec analyse même en l’absence de gain. |
| CR-05 | Le choix final est fondé sur les mesures de validation et les contraintes d’utilisation. | Justification du modèle retenu et évaluation finale sur le test réservé. |
| CR-06 | Le modèle et son prétraitement peuvent être rechargés. | Prédiction après rechargement et comparaison avec l’exécution de référence. |
| CR-07 | L’API produit un masque valide et gère les entrées invalides prévues. | Vérifications fonctionnelles du format, des dimensions et des identifiants retournés. |
| CR-08 | L’application permet le parcours demandé et présente les trois vues. | Démonstration par sélection d’un identifiant et appel à l’API. |
| CR-09 | L’API et le frontend communiquent depuis leurs déploiements cloud. | Essai du parcours complet et mesures de latence en production. |
| CR-10 | Le notebook permet de reprendre le pipeline avec des instructions suffisantes. | Vérification de l’ordre d’exécution, des chemins configurables, des dépendances et des artefacts. |
| CR-11 | Les cinq livrables respectent les consignes de contenu et de format. | Relecture finale, contrôle du ZIP, répétition de 15 à 25 minutes et préparation de la démonstration enregistrée. |

Les objectifs chiffrés de qualité, de latence et de mémoire seront inscrits après le premier essai de faisabilité, avant les optimisations. Ils resteront des objectifs internes distincts des exigences officielles. Une progression systématique B0 < B1 < B2 < B3 n’est pas une condition de réussite : la qualité de l’expérimentation et l’interprétation des résultats priment sur cette hypothèse.

## 7. Planning des étapes

Le planning est séquencé par dépendances. Aucune échéance de soutenance ni disponibilité hebdomadaire n’ayant été fournie, les dates et durées seront fixées après vérification des données, de l’accès GPU et du temps d’entraînement d’un essai court.

| Étape | Travaux | Dépendance | Jalon de sortie |
| --- | --- | --- | --- |
| 0 — Cadrage | Consolider exigences, benchmark, critères et points ouverts. | Consignes et échanges. | Présent document de référence. |
| 1 — Environnement et faisabilité | Préparer Python/Keras, accès GPU et sauvegardes ; résoudre la voie d’extraction DINOv2. | 0. | Chargement de données et essai technique possibles. |
| 2 — Données | Inspecter les archives, apparier les fichiers, convertir les catégories, explorer les distributions et fixer les partitions. | 1. | Données et listes de partitions vérifiées. |
| 3 — Pipeline | Construire le générateur, le prétraitement, les transformations et les contrôles visuels ; arrêter métriques et budget. | 2. | Lots corrects et protocole figé pour le benchmark. |
| 4 — Baseline B0 | Extraire les caractéristiques DINOv2, entraîner la régression logistique et reconstruire les masques. | 3. | Première ligne du benchmark avec qualité et coût complet. |
| 5 — U-Net B1 | Entraîner un U-Net simple sans augmentation et analyser ses erreurs. | 4. | Référence Keras et artefact sauvegardé. |
| 6 — Encodeur B2 | Expérimenter VGG16 ou ResNet, avec une stratégie de gel/dégel documentée. | 5. | Comparaison du U-Net simple et de la variante préentraînée. |
| 7 — Augmentation B3 | Reprendre B1 avec augmentation ; réaliser B4 si les ressources le permettent. | 6. | Effet de l’augmentation quantifié. |
| 8 — Sélection et export | Comparer les configurations, choisir sur validation, évaluer sur test et préparer l’inférence rechargeable. | 7. | Modèle final, tableau de résultats et procédure de prédiction. |
| 9 — API | Définir le contrat, intégrer le modèle et vérifier les réponses et erreurs. | 8. | API fonctionnelle localement. |
| 10 — Interface | Construire la sélection par identifiant, l’appel API et les vues comparatives. | 9 pour l’intégration. | Parcours complet fonctionnel localement. |
| 11 — Cloud | Déployer les deux services, configurer leur communication et vérifier le parcours et les ressources. | 9 et 10. | Démonstration en production opérationnelle. |
| 12 — Remise et soutenance | Finaliser notebook, note technique, diapositives, ZIP et répétition. | 8 et 11. | Dossier conforme et présentation prête. |

La recherche bibliographique, la tenue du journal d’expériences et la rédaction de la note technique se poursuivent des étapes 1 à 12. Le contrat API et les esquisses d’interface peuvent être préparés pendant les entraînements ; leur intégration définitive dépend du modèle exporté. Une marge sera prévue pour les reprises d’entraînement et les ajustements de déploiement.

## 8. Livrables à remettre

| N° | Livrable | Contenu principal |
| --- | --- | --- |
| 1 | Notebook et scripts associés | Pipeline complet, générateur, configurations, expériences, évaluation et visualisations. |
| 2 | API et éléments d’exécution | Code, dépendances, contrat d’utilisation, procédure de lancement et URL du service. |
| 3 | Application de présentation | Code, configuration d’accès à l’API, accès aux exemples et URL de démonstration. |
| 4 | Note technique, environ 10 pages | État de l’art, démarches comparées, architecture retenue, résultats, augmentation, limites et améliorations. |
| 5 | Support de présentation, 30 diapositives maximum | Démarche, principaux résultats, justification du choix et démonstration. |

Selon les captures fournies, les fichiers suivent le modèle `Nom_Prénom_n°du_livrable_nom_du_livrable_date_de_démarrage`, avec un mois et une année dans les exemples. Ils sont réunis dans un ZIP nommé `Titre_du_projet_nom_prénom`. La date officielle de démarrage et les noms définitifs seront vérifiés avant la remise.

## 9. Décisions à arrêter avant les étapes concernées

| Point ouvert | Moment prévu |
| --- | --- |
| Exhaustivité des exigences par rapport à la grille d’évaluation détaillée. | Avant de figer le protocole expérimental. |
| Complétude des données et disponibilité de masques pour l’évaluation finale. | Étape 2. |
| Voie technique DINOv2, compatibilité pédagogique et admissibilité au choix final. | Étape 1, avant B0. |
| Politique de `void`, pixels exclus, catégories absentes et métriques. | Étape 3, avant le benchmark. |
| Résolutions, GPU, budget d’entraînement, objectifs internes et dates. | Étapes 1 à 3, après un essai court. |
| Encodeur VGG16 ou ResNet, initialisation et stratégie de gel/dégel. | Avant B2. |
| Transformations d’augmentation et budget des comparaisons appariées. | Avant B3. |
| Choix API/frontend, format du masque, hébergement et budget cloud. | Conception des étapes 9 à 11, avec un essai de chargement du modèle avant déploiement. |

## 10. Sources du cadrage

- **Consignes principales :** captures de la mission et des livrables transmises dans la discussion, également présentes dans le dossier sous les noms `mission 1.png` à `mission 4.png` et `livrable 1.png` à `livrable 3.png`.
- **Orientation du benchmark :** échange avec l’utilisateur du 13 décembre 2026 : DINOv2 + régression logistique, U-Net, U-Net avec encodeur VGG16 ou ResNet, puis augmentation.
- **[R1]** Meta — [DINOv2, fiche du modèle](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) : caractéristiques spatiales et usages pour la segmentation. Consultée le 13 décembre 2026.
- **[R2]** Meta — [Dépôt officiel DINOv2](https://github.com/facebookresearch/dinov2) : implémentation officielle en PyTorch. Consulté le 13 décembre 2026.
- **[R3]** Cityscapes — [Définition officielle des labels et catégories](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py) : identifiants, catégories et attributs d’exclusion. Consultée le 13 décembre 2026.

Les choix de protocole proposés dans ce document sont distingués des exigences de la mission. Ils seront actualisés à partir des données inspectées et des premières mesures, en conservant les raisons des changements.
