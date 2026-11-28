# Ergo Sensor v3.0 - Structure du Projet

Ce document détaille l'organisation du dépôt Ergo Sensor, expliquant le rôle de chaque module et répertoire clé.

---

## 📂 Arborescence du Système

```text
Ergo_Sensor/
├── src/ergo_sensor/
│   ├── app.py                 # Factory/instance Flask et routes
│   ├── config.py              # Configuration centralisée
│   ├── ai/                    # Chargement IA et extraction de features
│   ├── biomechanics/          # Angles, risque, RULA et REBA
│   ├── services/              # Flux temps réel, Firebase et rapports
│   └── storage/               # CSV et stockage Firebase
├── static/                    # Actifs frontend (CSS, JS, images)
├── templates/                 # Modèles HTML Jinja2
├── tests/                     # Tests unitaires et d'intégration
├── scripts/                   # Entraînement, évaluation et tests de charge
├── models/                    # Modèles sérialisés et métadonnées
├── docs/                      # Documentation technique
├── csv_data/                  # Sessions CSV locales
├── reports/                   # Rapports PDF générés
├── run.py                     # Point d'entrée recommandé
└── app.py                     # Point d'entrée compatible avec l'ancien usage
```

---

## 🛠️ Modules de Base

### 1. Ingestion et Flux Temps Réel
- **`app.py`** : Gère le serveur HTTP et les espaces de noms Socket.IO.
- **`firebase_listener.py`** : S'abonne aux événements Firebase pour une latence minimale.
- **`socket_manager.py`** : Diffuse les mesures traitées aux clients web.

### 2. Moteur de Calcul (Le "Cœur")
- **`angle_math.py`** : Transforme les quaternions bruts en angles articulaires cliniques.
- **`rula_engine.py` / `reba_engine.py`** : Applique les algorithmes de notation ergonomique validés.
- **`data_processor.py`** : Synchronise les capteurs et déclenche les inférences.

### 3. Intelligence Artificielle (L' "Intelligence")
- **`ai_engine.py`** : Exécute l'ensemble de modèles en temps réel.
- **`feature_extractor.py`** : Construit la fenêtre temporelle dynamique de 1.5s (15 trames).
- **`retrain_v3.py`** : Gère le réentraînement et la validation `TimeSeriesSplit`.

### 4. Sortie et Reporting (La "Valeur")
- **`report_generator.py`** : Produit des rapports de qualité médicale intégrant les insights de l'IA.
- **`csv_logger.py`** : Assure que chaque mouvement est enregistré pour l'audit futur.

---

## 🔄 Flux de Travail Technique

1. **Capture** : L'ESP32 envoie les données à Firebase.
2. **Traitement** : Le backend Python convertit, note et prédit.
3. **Visualisation** : Socket.IO pousse les données vers le tableau de bord 3D.
4. **Audit** : Un PDF est généré à la fin de la session pour le clinicien.
