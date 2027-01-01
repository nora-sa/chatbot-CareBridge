# CareBridge

Assistant d'information médicale avec FastAPI, recherche documentaire FAISS et
interface en français et en tunisien. CareBridge ne pose pas de diagnostic et
ne remplace pas un professionnel de santé.

## Prérequis

- Windows 10/11
- Python 3.12
- Une connexion Internet pour installer les dépendances et télécharger le modèle
  multilingue lors de sa première utilisation
- Une clé API Groq personnelle pour générer les réponses médicales

## Installation et lancement sous PowerShell

Ouvrir PowerShell dans le dossier du projet :

```powershell
cd "C:\chemin\vers\chatbot"
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Dans `.env`, remplacer `your_groq_api_key_here` par sa propre clé Groq. Ne pas
envoyer ce fichier à quelqu'un et ne jamais publier la clé.

Lancer ensuite l'application :

```powershell
.\venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8765
```

Ouvrir **http://127.0.0.1:8765/** dans le navigateur. L'API FastAPI est
documentée sur **http://127.0.0.1:8765/docs** et son état se vérifie sur
**http://127.0.0.1:8765/health**.

Cette adresse est locale : chaque personne qui reçoit le dossier doit lancer
l'application sur son propre ordinateur. Elle ne rend pas le site accessible
sur Internet.

## Historique et confidentialité

Les conversations sont enregistrées dans le stockage local du navigateur, sur
cet ordinateur uniquement. Elles ne sont pas synchronisées avec le serveur ni
avec d'autres appareils. Utiliser un profil de navigateur personnel, éviter les
informations permettant d'identifier une personne et supprimer les discussions
depuis la barre latérale lorsque nécessaire.

## Préparer le dossier à partager

Envoyer une archive contenant le code, `static/`, `tests/`, `docs/`,
`requirements.txt` et les fichiers `data/` nécessaires au RAG. Ne pas inclure :

- `venv/` ou `__pycache__/` : l'autre personne installera les dépendances sur
  son propre ordinateur ;
- `.env` : il contient une clé secrète. Envoyer `.env.example` à la place ;
- les fichiers de données personnelles tels que `patients.csv`,
  `dossiers_medicaux.csv`, `medecins.csv`, `rendez_vous.csv` et leurs variantes
  nettoyées, sauf s'ils sont fictifs ou explicitement anonymisés et autorisés.

Pour le RAG, conserver les fichiers d'index FAISS et leurs passages associés
dans `data/`. Si les imports BDPM ou openFDA sont encore en cours, le corpus
partagé peut être incomplet. Vérifier les fichiers de métadonnées et suivre
[`docs/medication_rag.md`](docs/medication_rag.md) pour terminer l'import et
reconstruire les index. Après reconstruction, redémarrer Uvicorn.

## Sécurité

Ne pas exposer le serveur de développement sur Internet. Pour un accès public,
déployer l'application avec HTTPS, authentification et gestion sécurisée des
secrets. Les réponses et les corpus doivent être relus par des professionnels
avant tout usage clinique.
