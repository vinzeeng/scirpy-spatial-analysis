# SCP2176 für die Bachelorarbeit

Öffne `main.py` im Editor und starte die Datei über **Run** mit der
Projektumgebung `.venv`. Oben in `main.py` kannst du den Schalter für jede Grafik auf `True`
setzen, wenn ein Fenster aufgehen soll. Schließe jedes Fenster, um
weiterzumachen. Die Grafiken werden bei jedem Lauf gespeichert.

In `main.py` stehen die Analyseschritte in der Reihenfolge des Laufs.
Jede Analyse liegt in einer eigenen Python-Datei. `spatial_data.py` lädt die
gemeinsamen Eingabedaten. Die Datenlinks zeigen auf den vorhandenen SCP2176-
und IggyTop-Export.

Die Ausgaben stehen in `presentation/figures/` und
`analysis/tumour_region_tcr/`, jeweils unter `local-analysis/`.

Die Netzwerke zeigen TCRdist-Ähnlichkeitscluster. Der Tumorvergleich gruppiert
CD8-Zellen mit exakten kanonischen α/β-CDR3-Paaren. Der explorative Fisher-Test
verwendet Zellen mit erfasstem Paar und berücksichtigt räumliche Abhängigkeit
nicht.

Die PowerPoint-Datei liegt in `presentation/`. Frühere Grafiken und
Ergebnistabellen findest du in `previous-results/`.
