"""Worker del PC con GPU: reclama trabajos del portal de actas, corre el pipeline y entrega el resultado.

Solo usa la biblioteca estándar de Python (3.10 o superior): en el PC basta el python3 del sistema.
Se ejecuta desde la carpeta del pipeline con `python3 -m worker`. Ver worker/README.md.
"""
VERSION = "1.0"
