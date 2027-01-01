# Données médicaments et pipeline RAG

## Sources et périmètre

Le catalogue des spécialités et substances actives provient de la [Base de
données publique des médicaments](https://base-donnees-publique.medicaments.gouv.fr/).
Le script `import_medicament_rcp.py` récupère, pour les substances demandées
ou pour toutes les spécialités commercialisées monocomposantes, leurs rubriques
RCP officielles :
indications (4.1), contre-indications (4.3), précautions (4.4), interactions
(4.5), effets indésirables (4.8) et propriétés pharmacodynamiques / classe
pharmacothérapeutique (5.1) lorsqu'elles sont disponibles. La rubrique 4.2
(posologie) n'est pas indexée. L'import complet est reprenable : les fiches
traitées et celles sans rubriques ciblées sont suivies dans
`data/medicament_rcp_import_progress.jsonl`; les rubriques disponibles sont
consignées dans `data/medicament_rcp_metadata.json`.

Les étiquettes openFDA sont conservées dans un corpus, des passages et un index
FAISS séparés (`openfda_drug_label_*`). Elles décrivent l'étiquetage américain
soumis par les fabricants. openFDA indique que ses enregistrements sont
reformatés par l'API et ne sont pas vérifiés par la FDA ; ils peuvent différer
des produits actuellement commercialisés ou de l'étiquetage approuvé. Le RAG
privilégie le RCP BDPM correspondant et n'utilise openFDA qu'en secours, en
signalant son territoire et ses limites. La rubrique de posologie FDA n'est pas
importée.

Le corpus MedQA existant est conservé. Le nettoyage normalise Unicode et espaces
et supprime uniquement les lignes entièrement identiques. Une question présente
dans plusieurs contextes est conservée. Avant indexation, une similarité
sémantique question-réponse inférieure à 0,30 écarte le document du RAG ; ce
filtre signale un défaut de pertinence, pas une validation médicale. Le fichier
source et le CSV nettoyé ne sont pas filtrés par ce seuil. Les données MedQA
restent non validées cliniquement.

Les fichiers sources `data/medqa_fr_2000.csv`, `data/CIS_bdpm.txt` et
`data/CIS_COMPO_bdpm.txt` sont conservés. Les fichiers `*_clean.csv`,
`medicaments_fr.jsonl`, les documents, passages, embeddings et index sont des
sorties régénérables. Le lecteur du catalogue signale le numéro de ligne d'un
JSONL incorrect au lieu d'ignorer ou de corriger silencieusement des données.
Les noms de substances du catalogue de recherche sont dédupliqués ; les lignes
de composition détaillées de la BDPM restent conservées dans les métadonnées.

## Français et tunisien

L'API accepte `language` avec `auto`, `fr` ou `tn`. La détection automatique
repère notamment l'alphabet arabe et des marqueurs courants d'Arabizi tunisien.
La question originale, y compris l'alphabet arabe, est transmise au modèle
d'embedding multilingue. Le corpus MedQA demeure francophone : la compréhension
de la darija ne garantit donc pas qu'un passage pertinent existe. En l'absence
de source pertinente, CareBridge s'abstient. Les réponses tunisiennes sont
générées par le modèle et doivent être évaluées par des locuteurs tunisiens ;
les expressions fixes d'urgence sont fournies directement par l'application.

L'historique de l'interface est conservé uniquement en mémoire dans l'onglet
courant et disparaît au rechargement. Les retours Utile / Pas utile ne stockent
pas la question ni la réponse.

## Préparer et indexer MedQA

Depuis la racine du projet, dans PowerShell :

```powershell
.\venv\Scripts\python.exe clean_medqa.py
.\venv\Scripts\python.exe check_data_quality.py
.\venv\Scripts\python.exe prepare_medqa_documents.py --min-relevance 0.30
.\venv\Scripts\python.exe chunk_medqa.py
.\venv\Scripts\python.exe create_embeddings.py
.\venv\Scripts\python.exe build_faiss.py
```

Cette chaîne reconstruit uniquement l'index MedQA, nécessaire après le filtrage
des réponses peu pertinentes.
`check_data_quality.py` écrit un audit complémentaire dans
`data/medqa_quality_audit.json` ; il ne modifie pas le CSV source.

## Importer et indexer les RCP BDPM

Pour couvrir tous les produits commercialisés monocomposants du catalogue,
l'import peut être lancé en lots reprenables. Chaque lot respecte une pause
de 1 seconde entre les requêtes. En cas de limitation HTTP 429, le script
respecte `Retry-After` ou s'arrête en conservant sa progression ; relancez
après le délai indiqué. Les CIS déjà traités ne sont pas redemandés.

```powershell
do {
    .\venv\Scripts\python.exe import_medicament_rcp.py --all-commercialized --max-products 250 --delay-seconds 1
    if ($LASTEXITCODE -ne 0) { throw "Échec de l'import RCP." }
    $state = Get-Content .\data\medicament_rcp_metadata.json -Raw | ConvertFrom-Json
} while (-not $state.complete)

.\venv\Scripts\python.exe chunk_medicament_rcp.py
.\venv\Scripts\python.exe create_medicament_rcp_embeddings.py
.\venv\Scripts\python.exe build_medicament_rcp_faiss.py
```

Pour n'importer qu'une sélection, répéter `--substance` et utiliser
`--limit-per-substance`. L'import RCP ne remplace pas le catalogue BDPM. Il
utilise les produits déjà présents dans `data/medicaments_fr.jsonl`; pour
actualiser les tables officielles et le catalogue avant l'import, lancer :

```powershell
.\venv\Scripts\python.exe import_medicaments_bdpm.py --refresh
```

## Importer openFDA sans mélanger les sources

L'import openFDA est reprenable par substance. Sans clé, il respecte la limite
documentée de 1 000 requêtes par jour ; les substances restantes pourront être
traitées lors d'un prochain lot. Une clé gratuite peut être définie localement
dans `OPENFDA_API_KEY` pour augmenter le quota. Ne pas enregistrer ni transmettre
cette clé dans le dépôt ou le chat.

```powershell
.\venv\Scripts\python.exe import_openfda_labels.py --all-bdpm --limit-per-substance 5
```

Relancer l'import lors des prochains jours jusqu'à ce que
`data/openfda_drug_label_metadata.json` indique `complete: true`. Ne construire
les passages et l'index qu'après cette confirmation :

```powershell
.\venv\Scripts\python.exe chunk_openfda_drug_labels.py
.\venv\Scripts\python.exe create_openfda_embeddings.py
.\venv\Scripts\python.exe build_openfda_faiss.py
```

L'import conserve la juridiction américaine, l'identifiant de l'étiquette, la
date d'effet et l'URL openFDA. Il exclut `dosage_and_administration`.

## Relecture humaine requise

Les statuts machine ne remplacent pas une validation clinique :

| Corpus | Statut | Relecture requise |
| --- | --- | --- |
| MedQA français | Non validé cliniquement | Médecin ou pharmacien |
| RCP BDPM | Source réglementaire française, non relue indépendamment par CareBridge | Pharmacien ou professionnel compétent |
| Étiquettes openFDA | Étiquetage américain soumis par fabricant ; non vérifié par la FDA | Professionnel compétent, avec vérification de la juridiction |
| Réponses en tunisien | Générées à partir des sources disponibles ; pas de corpus médical tunisien validé | Locuteur natif tunisien et professionnel de santé |

Cette validation reste à effectuer avant tout usage clinique. CareBridge ne
présente pas ces corpus comme certifiés médicalement.

## Vérification

Les index FAISS sont chargés en mémoire au démarrage. Après leur
reconstruction, arrêtez puis relancez Uvicorn pour que l'API prenne en compte
les nouveaux fichiers.

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe -m uvicorn main:app --reload
```

La route `GET /health` vérifie le démarrage de l'API. Les réponses sur un
médicament doivent s'abstenir si aucun passage RCP pertinent n'a été retrouvé.
La réponse JSON de `/api/chat` comprend `answer`, `language` et `sources`.
Les symptômes d'urgence détectés par mots-clés sont orientés vers les services
d'urgence ; cette détection n'est pas exhaustive et ne remplace pas les secours.
Ces garde-fous ne remplacent ni une relecture clinique des données ni un avis
médical ou pharmaceutique.

Pour autoriser un autre frontend, définir explicitement ses origines dans
`CAREBRIDGE_ALLOWED_ORIGINS`, séparées par des virgules. Sans cette variable,
le frontend servi par FastAPI fonctionne en même origine et aucun CORS large
n'est activé.
