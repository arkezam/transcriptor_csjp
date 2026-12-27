"""Clasificación de actos y redacción de resúmenes con el LLM, a partir del contexto que da el portal.

- Clasificar (solo ANALISIS_IA): lotes de intervenciones con algunas vecinas como contexto. El esquema
  obliga a elegir un acto de la lista cerrada y a devolver exactamente las intervenciones pedidas.
- Redactar: una consulta por resumen o informe. Nunca fórmulas, resoluciones ni lo que escribió Relatoría.

El portal no manda nombres ni el número de expediente: solo roles. Aquí no se registra ningún texto
de la audiencia, solo cifras.
"""
import hashlib
import logging
import re
from pathlib import Path

from .config import Config
from .llm import RespuestaInvalida
from .pipeline import Cancelado

log = logging.getLogger(__name__)

PROMPTS = Path(__file__).resolve().parent / "prompts"
REDACTABLES = {"RESUMEN", "INFORME"}
LADOS = ["DEMANDANTE", "DEMANDADO"]
TURNOS = ["ARGUMENTO", "REPLICA", "DUPLICA"]
# Límites del backend (ResultadoAnalisisRequest): pasarse rechaza el resultado completo
MAX_TEXTO, MAX_CITAS, MAX_CITA, MAX_MODELO = 5000, 4, 500, 150
# Al clasificar basta el comienzo y el final de una intervención larga
MAX_CARACTERES_CLASIFICAR = 1500
CARACTERES_POR_TOKEN = 3.0
TOKENS_RESERVADOS = 1600  # instrucciones y respuesta de la redacción
COLA_AUDIO = re.compile(
    r"[\s,;.]*(?:(?:y|con|siendo)\s+)?(?:los\s+)?(?:dem[aá]s|m[aá]s)\s+detalles\s+(?:que\s+)?(?:obran\s+|constan\s+|quedan\s+)?"
    r"(?:registrad[oa]s|grabad[oa]s)\s+en\s+(?:el\s+)?audio\s*\.?\s*$", re.IGNORECASE)

ESQUEMA_REDACCION = {
    "type": "object",
    "properties": {
        "redaccion": {"type": "string", "minLength": 1},
        "citas": {"type": "array", "items": {"type": "string", "minLength": 1}, "maxItems": MAX_CITAS},
    },
    "required": ["redaccion", "citas"],
    "additionalProperties": False,
}


class Analizador:
    def __init__(self, llm, cfg: Config, prompts: Path = PROMPTS):
        self.llm = llm
        self.cfg = cfg
        self.prompt_clasificar = (prompts / "clasificar.md").read_text(encoding="utf-8")
        self.prompt_redactar = (prompts / "redactar.md").read_text(encoding="utf-8")

    @property
    def version_prompt(self) -> str:
        """Cambia sola cuando se edita un prompt; se guarda junto al resultado en el portal."""
        c = hashlib.sha256(self.prompt_clasificar.encode("utf-8")).hexdigest()[:8]
        r = hashlib.sha256(self.prompt_redactar.encode("utf-8")).hexdigest()[:8]
        return f"c{c}-r{r}"

    def procesar(self, ctx: dict, progreso, cancelado) -> dict:
        """El cuerpo de PUT /resultados/analisis para un trabajo ANALISIS_IA o REDACCION."""
        tipo = ctx["tipo"]
        actos = {a["codigo"]: a for a in ctx["actos"]}
        lista = ctx["intervenciones"]
        clasificaciones: list[dict] = []
        if tipo == "ANALISIS_IA":
            progreso("CLASIFICACION", 0)
            clasificaciones = self.clasificar(ctx, lambda f: progreso("CLASIFICACION", 50 * f), cancelado)
            nuevo = {c["intervencionId"]: c["acto"] for c in clasificaciones}
            # Se redacta según el acto final: si el LLM cambió el acto, el servidor decide con el nuevo
            pendientes = [i for i in lista if not i.get("textoManual") and _texto(i)
                          and _tipo_redaccion(actos, nuevo.get(i["id"], i.get("acto"))) in REDACTABLES]
            base, ancho = 50, 50
        else:
            nuevo = {}
            pendientes = [i for i in lista if i.get("redactar") and not i.get("textoManual") and _texto(i)]
            base, ancho = 0, 100
        progreso("REDACCION", base)
        redacciones: list[dict] = []
        omitidas = 0
        for k, i in enumerate(pendientes):
            if cancelado is not None and cancelado.is_set():
                raise Cancelado("redacción")
            r = self.redactar(i, actos.get(nuevo.get(i["id"], i.get("acto"))) or {})
            if r:
                redacciones.append(r)
            else:
                omitidas += 1
            progreso("REDACCION", base + ancho * (k + 1) / len(pendientes))
        if pendientes and not redacciones and tipo == "REDACCION":
            raise RespuestaInvalida(f"El LLM no logró redactar ninguna de las {len(pendientes)} intervenciones.")
        log.info("Análisis: %d clasificadas, %d redactadas, %d sin redactar", len(clasificaciones), len(redacciones), omitidas)
        return {
            "modelo": self.llm.modelo[:MAX_MODELO],
            "versionPrompt": self.version_prompt,
            "clasificaciones": clasificaciones,
            "redacciones": redacciones,
        }

    # ---------- clasificar

    def clasificar(self, ctx: dict, progreso, cancelado) -> list[dict]:
        lista = ctx["intervenciones"]
        objetivos = [k for k, i in enumerate(lista) if not i.get("clasificacionManual") and _texto(i)]
        if not objetivos:
            return []
        tam, vecinos = self.cfg.llm_lote, self.cfg.llm_vecinos
        lotes = [objetivos[x:x + tam] for x in range(0, len(objetivos), tam)]
        sistema = self._sistema_clasificar(ctx)
        resultado: list[dict] = []
        fallidos = 0
        for n, lote in enumerate(lotes, 1):
            if cancelado is not None and cancelado.is_set():
                raise Cancelado("clasificación")
            ventana = range(max(0, lote[0] - vecinos), min(len(lista), lote[-1] + vecinos + 1))
            pedidas = {lista[k]["orden"]: lista[k] for k in lote}
            mensajes = [{"role": "system", "content": sistema},
                        {"role": "user", "content": _usuario_clasificar(ctx, lista, ventana, set(lote))}]
            try:
                datos = self._pedir(mensajes, esquema_clasificacion(ctx, list(pedidas)), "clasificacion",
                                    max_tokens=90 * len(lote) + 256)
                resultado += leer_clasificaciones(datos, pedidas, ctx)
            except RespuestaInvalida as e:
                fallidos += 1
                log.warning("Lote %d de %d sin clasificar (queda la clasificación por reglas): %s", n, len(lotes), e)
            progreso(n / len(lotes))
        if fallidos == len(lotes):
            raise RespuestaInvalida(f"El LLM no logró clasificar ninguno de los {len(lotes)} lotes.")
        return resultado

    def _sistema_clasificar(self, ctx: dict) -> str:
        secciones = {s["codigo"]: s["etiqueta"] for s in ctx["secciones"]}
        lineas = []
        for a in ctx["actos"]:
            extra = ""
            if a.get("seccionPorDefecto"):
                extra += f" (sección {a['seccionPorDefecto']})"
            if a.get("requiereDestino"):
                extra += " [indica la parte]"
            lineas.append(f"- {a['codigo']}: {a['etiqueta']}{extra}")
        return (self.prompt_clasificar
                .replace("{{ACTOS}}", "\n".join(lineas))
                .replace("{{SECCIONES}}", "; ".join(f"{c} ({e})" for c, e in secciones.items()))
                .replace("{{SUBTIPOS}}", "; ".join(ctx.get("subtiposIncidencia") or [])))

    # ---------- redactar

    def redactar(self, i: dict, acto: dict) -> dict | None:
        texto = _texto(i)
        if len(texto) / CARACTERES_POR_TOKEN + TOKENS_RESERVADOS > self.cfg.llm_contexto:
            log.warning("Intervención #%s: %d caracteres no entran en el contexto del LLM (LLM_CONTEXTO); "
                        "la redacta Relatoría", i.get("orden"), len(texto))
            return None
        usuario = (f"Interviene: {i.get('hablante') or 'Voz sin identificar'}\n"
                   f"Acto: {acto.get('etiqueta') or i.get('acto') or 'Sin clasificar'}\n"
                   f"<intervencion>\n{_neutralizar(texto)}\n</intervencion>")
        mensajes = [{"role": "system", "content": self.prompt_redactar}, {"role": "user", "content": usuario}]
        try:
            datos = self._pedir(mensajes, ESQUEMA_REDACCION, "redaccion", max_tokens=1024)
        except RespuestaInvalida as e:
            log.warning("Intervención #%s sin redactar: %s", i.get("orden"), e)
            return None
        redaccion = limpiar_redaccion(datos.get("redaccion"))
        if not redaccion:
            log.warning("Intervención #%s: el LLM devolvió una redacción vacía", i.get("orden"))
            return None
        if len(redaccion) > MAX_TEXTO:
            log.warning("Intervención #%s: redacción de %d caracteres, más que el máximo del portal", i.get("orden"), len(redaccion))
            return None
        citas = [c.strip()[:MAX_CITA] for c in (datos.get("citas") or []) if isinstance(c, str) and c.strip()]
        return {"intervencionId": i["id"], "texto": redaccion, "citas": citas[:MAX_CITAS]}

    def _pedir(self, mensajes: list[dict], esquema: dict, nombre: str, max_tokens: int) -> dict:
        """Un reintento con otra semilla si la respuesta no sirve. Si el LLM no responde, sube el error."""
        try:
            return self.llm.json(mensajes, esquema, nombre, max_tokens, semilla=7)
        except RespuestaInvalida as e:
            log.info("Respuesta del LLM no válida (%s); se reintenta", e)
            return self.llm.json(mensajes, esquema, nombre, max_tokens, semilla=8)


def esquema_clasificacion(ctx: dict, numeros: list[int]) -> dict:
    item = {
        "type": "object",
        "properties": {
            "n": {"enum": numeros},
            "acto": {"enum": [a["codigo"] for a in ctx["actos"]]},
            "seccion": {"enum": [s["codigo"] for s in ctx["secciones"]] + [None]},
            "destino": {"enum": LADOS + [None]},
            "turno": {"enum": TURNOS + [None]},
            "subtipo": {"enum": list(ctx.get("subtiposIncidencia") or []) + [None]},
        },
        "required": ["n", "acto", "seccion", "destino", "turno", "subtipo"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"clasificaciones": {"type": "array", "items": item,
                                           "minItems": len(numeros), "maxItems": len(numeros)}},
        "required": ["clasificaciones"],
        "additionalProperties": False,
    }


def leer_clasificaciones(datos: dict, pedidas: dict[int, dict], ctx: dict) -> list[dict]:
    """Solo lo que cumple el contrato del portal: intervenciones pedidas, una vez cada una, actos de la lista."""
    items = datos.get("clasificaciones")
    if not isinstance(items, list):
        raise RespuestaInvalida("Falta la lista «clasificaciones».")
    actos = {a["codigo"] for a in ctx["actos"]}
    secciones = {s["codigo"] for s in ctx["secciones"]}
    subtipos = set(ctx.get("subtiposIncidencia") or [])
    vistas: set[int] = set()
    salida = []
    for it in items:
        if not isinstance(it, dict):
            continue
        n = it.get("n")
        i = pedidas.get(n) if isinstance(n, int) else None
        if i is None or n in vistas or it.get("acto") not in actos:
            continue
        vistas.add(n)
        subtipo = it.get("subtipo")
        salida.append({
            "intervencionId": i["id"],
            "acto": it["acto"],
            "seccion": it.get("seccion") if it.get("seccion") in secciones else None,
            "destino": it.get("destino") if it.get("destino") in LADOS else None,
            "subtipoIncidencia": subtipo if subtipo in subtipos else None,
            "turno": it.get("turno") if it.get("turno") in TURNOS else None,
        })
    return salida


def limpiar_redaccion(texto) -> str:
    if not isinstance(texto, str):
        return ""
    texto = " ".join(texto.split())
    sin_cola = COLA_AUDIO.sub("", texto).rstrip(" ,;")
    if sin_cola != texto and sin_cola and sin_cola[-1] not in ".!?":
        sin_cola += "."
    return sin_cola


def _usuario_clasificar(ctx: dict, lista: list[dict], ventana: range, pedidas: set[int]) -> str:
    resolucion = {"SENTENCIA": "una sentencia", "AUTO": "un auto"}.get(ctx.get("tipoResolucion"), "(sin indicar)")
    apelante = {"DEMANDANTE": "la parte demandante", "DEMANDADO": "la parte demandada",
                "AMBOS": "ambas partes"}.get(ctx.get("apelante"), "(sin indicar)")
    partes = [f"Se apela {resolucion}; apela {apelante}.",
              'Intervenciones en orden. Clasifica solo las que tienen clasificar="si".', ""]
    for k in ventana:
        i = lista[k]
        atributos = [f'n="{i["orden"]}"', f'tiempo="{_tiempo(i.get("inicioSeg"))}"',
                     f'hablante="{_atributo(i.get("hablante") or "Voz sin identificar")}"']
        if i.get("lado"):
            atributos.append(f'lado="{i["lado"]}"')
        if k in pedidas:
            atributos += ['clasificar="si"', f'sugerencia="{i.get("acto") or "SIN_CLASIFICAR"}"']
        else:
            atributos += ['clasificar="no"', f'acto="{i.get("acto") or "SIN_CLASIFICAR"}"']
        texto = _recortar(_texto(i), MAX_CARACTERES_CLASIFICAR)
        partes.append(f"<intervencion {' '.join(atributos)}>\n{_neutralizar(texto)}\n</intervencion>")
    return "\n".join(partes)


def _texto(i: dict) -> str:
    return (i.get("texto") or "").strip()


def _tipo_redaccion(actos: dict, codigo: str | None) -> str | None:
    return (actos.get(codigo) or {}).get("tipoRedaccion")


def _recortar(texto: str, maximo: int) -> str:
    if len(texto) <= maximo:
        return texto
    cabeza = int(maximo * 0.7)
    return f"{texto[:cabeza]} […] {texto[-(maximo - cabeza - 5):]}"


def _neutralizar(texto: str) -> str:
    """Que lo dicho en la audiencia no pueda cerrar la etiqueta <intervencion> ni abrir otra."""
    return texto.replace("<", "‹").replace(">", "›")


def _atributo(valor: str) -> str:
    return _neutralizar(valor).replace('"', "'")


def _tiempo(segundos) -> str:
    s = int(segundos or 0)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"
