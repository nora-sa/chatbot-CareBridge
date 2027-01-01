import argparse
from email.utils import parsedate_to_datetime
from io import BytesIO
import json
import re
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from medicine_catalog import (
    normalize_tokens,
    unique_active_substance_names,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CATALOG_PATH = DATA_DIR / "medicaments_fr.jsonl"
OUTPUT_PATH = DATA_DIR / "medicament_rcp_documents.jsonl"
METADATA_PATH = DATA_DIR / "medicament_rcp_metadata.json"
PROGRESS_PATH = DATA_DIR / "medicament_rcp_import_progress.jsonl"
SOURCE_BASE_URL = (
    "https://base-donnees-publique.medicaments.gouv.fr/medicament"
)

RCP_SECTIONS = {
    "4.1": "Indications thérapeutiques",
    "4.3": "Contre-indications",
    "4.4": "Mises en garde et précautions d'emploi",
    "4.5": "Interactions",
    "4.8": "Effets indésirables",
    "5.1": "Propriétés pharmacodynamiques et classe thérapeutique",
}


class VisibleTextParser(HTMLParser):
    BLOCK_TAGS = {
        "article", "br", "dd", "div", "dl", "dt", "h1", "h2", "h3",
        "h4", "h5", "li", "ol", "p", "section", "table", "td", "th",
        "tr", "ul",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.ignored_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.ignored_depth += 1
        elif not self.ignored_depth and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.ignored_depth:
            self.ignored_depth -= 1
        elif not self.ignored_depth and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.ignored_depth:
            self.parts.append(data)


def extract_visible_text(page_html):
    parser = VisibleTextParser()
    parser.feed(page_html)
    lines = []
    for line in "".join(parser.parts).splitlines():
        normalized = re.sub(r"\s+", " ", line).strip()
        if normalized:
            lines.append(normalized)
    return "\n".join(lines)


def extract_rcp_sections(page_html):
    text = extract_visible_text(page_html)
    marker = re.search(
        r"Résumé des Caractéristiques du Produit",
        text,
        flags=re.IGNORECASE,
    )
    if marker:
        text = text[marker.end():]

    headings = list(re.finditer(
        r"(?m)^\s*((?:4|5)\.\d{1,2})(?:\.|\s+)\s*(.*?)\s*$",
        text,
    ))
    extracted = {}
    for index, heading in enumerate(headings):
        section_number = heading.group(1)
        if section_number not in RCP_SECTIONS:
            continue
        end = (
            headings[index + 1].start()
            if index + 1 < len(headings)
            else len(text)
        )
        content = text[heading.end():end].strip()
        if content:
            extracted[section_number] = content
    return extracted


def extract_rcp_pdf_url(page_html, page_url):
    matches = re.finditer(
        r"<a\b[^>]*href=[\"']([^\"']+\.pdf(?:\?[^\"']*)?)[\"'][^>]*>"
        r"(.*?)</a>",
        page_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    for match in matches:
        href, anchor_content = match.groups()
        anchor_text = re.sub(r"<[^>]+>", " ", anchor_content)
        anchor_text = re.sub(r"\s+", " ", anchor_text).strip().casefold()
        if (
            "rcp" in href.casefold()
            or "product-information" in href.casefold()
            or "résumé des caractéristiques" in anchor_text
            or "resume des caracteristiques" in anchor_text
            or anchor_text == "en cliquant ici"
            or "vers le rcp" in anchor_text
        ):
            return urljoin(page_url, href)
    return None


def extract_rcp_sections_from_pdf(pdf_bytes):
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(pdf_bytes))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return extract_rcp_sections(text)


def load_catalog(path=CATALOG_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Catalogue absent : {path}. "
            "Lancez d'abord import_medicaments_bdpm.py."
        )
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def select_products(catalog, substance, limit):
    substance_tokens = set(normalize_tokens(substance))
    if not substance_tokens:
        raise ValueError(f"Substance invalide : {substance!r}")

    candidates = []
    for product in catalog:
        metadata = product.get("metadata", {})
        active_substances = unique_active_substance_names(
            product.get("active_substances", [])
        )
        if len(active_substances) != 1:
            continue
        if not substance_tokens.issubset(
            set(normalize_tokens(active_substances[0]))
        ):
            continue
        if normalize_tokens(
            metadata.get("commercialization_status", "")
        ) != ["commercialisee"]:
            continue
        candidates.append(product)

    candidates.sort(key=lambda product: (
        " ".join(normalize_tokens(product.get("name", ""))),
        product.get("cis", ""),
    ))
    return candidates[:limit]


def select_all_commercialized_single_ingredient_products(catalog):
    products = [
        product
        for product in catalog
        if len(unique_active_substance_names(
            product.get("active_substances", [])
        )) == 1
        and normalize_tokens(
            product.get("metadata", {}).get("commercialization_status", "")
        ) == ["commercialisee"]
    ]
    return sorted(products, key=lambda product: product.get("cis", ""))


def load_existing_document_summaries():
    summaries = {}
    if not OUTPUT_PATH.exists():
        return summaries

    with OUTPUT_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                document = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"JSON invalide dans {OUTPUT_PATH.name}, "
                    f"ligne {line_number}."
                ) from error
            metadata = document.get("metadata", {})
            cis = document.get("cis")
            if not cis:
                raise ValueError(
                    f"Identifiant CIS absent dans {OUTPUT_PATH.name}, "
                    f"ligne {line_number}."
                )
            summaries[cis] = {
                "cis": cis,
                "name": document.get("name", ""),
                "available_sections": metadata.get("available_sections", []),
                "source_url": metadata.get("source_url"),
                "rcp_updated_at": metadata.get("rcp_updated_at"),
            }
    return summaries


def load_progress_statuses():
    statuses = {}
    if not PROGRESS_PATH.exists():
        return statuses

    with PROGRESS_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"JSON invalide dans {PROGRESS_PATH.name}, "
                    f"ligne {line_number}."
                ) from error
            if item.get("status") in {"imported", "no_sections"}:
                statuses[item["cis"]] = item["status"]
    return statuses


def fetch_rcp_page(cis):
    url = f"{SOURCE_BASE_URL}/{cis}/extrait"
    content, charset = _fetch_url_bytes(url)
    return content.decode(charset, errors="replace"), url


def _fetch_url_bytes(url):
    request = Request(
        url,
        headers={"User-Agent": "CareBridge/1.0 (medical information retrieval)"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                charset = response.headers.get_content_charset() or "utf-8"
                return response.read(), charset
        except HTTPError as error:
            if error.code == 429:
                if attempt == 2:
                    raise RuntimeError(
                        "Limite de requêtes atteinte par la source "
                        f"({url}). L'import reste reprenable ; relancez-le "
                        "après la pause demandée par le serveur."
                    ) from error
                retry_after = (
                    error.headers.get("Retry-After")
                    if error.headers
                    else None
                )
                try:
                    delay = float(retry_after)
                except (TypeError, ValueError):
                    try:
                        retry_at = parsedate_to_datetime(retry_after)
                        if retry_at.tzinfo is None:
                            retry_at = retry_at.replace(tzinfo=timezone.utc)
                        delay = max(
                            0,
                            (
                                retry_at - datetime.now(timezone.utc)
                            ).total_seconds(),
                        )
                    except (TypeError, ValueError, OverflowError):
                        delay = 10 * (2 ** attempt)
                if delay > 120:
                    raise RuntimeError(
                        "La source demande une pause de "
                        f"{delay:.0f} secondes pour {url}. L'import reste "
                        "reprenable ; relancez-le après cette pause."
                    ) from error
                time.sleep(delay)
                continue
            if error.code not in {500, 502, 503, 504} or attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Échec du téléchargement après plusieurs essais : {url}")


def fetch_document_bytes(url):
    content, _ = _fetch_url_bytes(url)
    return content


def make_rcp_document(
    product,
    page_html,
    url,
    retrieved_at,
    request_delay=0.0,
):
    sections = extract_rcp_sections(page_html)
    if not sections:
        pdf_url = extract_rcp_pdf_url(page_html, url)
        if pdf_url:
            if request_delay:
                time.sleep(request_delay)
            sections = extract_rcp_sections_from_pdf(
                fetch_document_bytes(pdf_url)
            )
            if sections:
                url = pdf_url
    if not sections:
        return None

    metadata = product.get("metadata", {})
    active_substances = unique_active_substance_names(
        product.get("active_substances", [])
    )
    section_contents = []
    for number, title in RCP_SECTIONS.items():
        if number in sections:
            section_contents.append(
                f"RCP {number} — {title} :\n{sections[number]}"
            )
    content = "\n\n".join([
        f"Médicament : {product['name']}",
        "Substance(s) active(s) : "
        + ", ".join(active_substances),
        *section_contents,
    ])
    source_name = (
        "EMA - Information produit européenne liée depuis la BDPM"
        if "ema.europa.eu" in url.casefold()
        else "BDPM - Résumé des caractéristiques du produit"
    )
    source_jurisdiction = (
        "European Union"
        if "ema.europa.eu" in url.casefold()
        else "France"
    )
    return {
        "document_id": f"bdpm_rcp_{product['cis']}",
        "cis": product["cis"],
        "name": product["name"],
        "content": content,
        "sections": {
            number: {
                "title": RCP_SECTIONS[number],
                "content": section_content,
            }
            for number, section_content in sections.items()
        },
        "metadata": {
            "cis": product["cis"],
            "name": product["name"],
            "active_substances": active_substances,
            "available_sections": list(sections),
            "source_type": "medication_rcp",
            "source_name": source_name,
            "source_url": url,
            "source_jurisdiction": source_jurisdiction,
            "authorization_holder": metadata.get("authorization_holder"),
            "retrieved_at": retrieved_at,
            "clinical_validation": "official_rcp",
            "rcp_updated_at": _get_rcp_update_date(page_html),
        },
    }


def _get_rcp_update_date(page_html):
    match = re.search(
        r"ANSM\s*-\s*Mis à jour le\s*:\s*(\d{2}/\d{2}/\d{4})",
        extract_visible_text(page_html),
        flags=re.IGNORECASE,
    )
    return match.group(1) if match else None


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Importe les rubriques de sécurité des RCP BDPM, par substance "
            "ou pour tous les médicaments commercialisés monocomposants."
        )
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--substance",
        action="append",
        help="Substance active à importer (répéter l'option si nécessaire).",
    )
    selection.add_argument(
        "--all-commercialized",
        action="store_true",
        help=(
            "Cible tous les produits commercialisés à substance unique. "
            "L'import reprend automatiquement après une interruption."
        ),
    )
    parser.add_argument(
        "--limit-per-substance",
        type=int,
        default=5,
        help="Nombre maximal de spécialités commerciales par substance.",
    )
    parser.add_argument(
        "--max-products",
        type=int,
        help="Nombre maximal de fiches à traiter lors de cette exécution.",
    )
    parser.add_argument(
        "--retry-no-sections",
        action="store_true",
        help="Retente les fiches auparavant traitées sans rubriques RCP.",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=1.0,
        help="Pause entre les requêtes BDPM (défaut : 0,5 seconde).",
    )
    args = parser.parse_args()
    if args.limit_per_substance < 1:
        raise ValueError("--limit-per-substance doit être supérieur à zéro.")
    if args.max_products is not None and args.max_products < 1:
        raise ValueError("--max-products doit être supérieur à zéro.")
    if args.delay_seconds < 0:
        raise ValueError("--delay-seconds ne peut pas être négatif.")

    catalog = load_catalog()
    if args.all_commercialized:
        selected = select_all_commercialized_single_ingredient_products(
            catalog
        )
        coverage_mode = "all_commercialized_single_ingredient_products"
    else:
        selected = []
        for substance in args.substance:
            products = select_products(
                catalog,
                substance,
                args.limit_per_substance,
            )
            if not products:
                raise ValueError(
                    f"Aucune spécialité monocomposant commercialisée trouvée "
                    f"pour {substance!r}."
                )
            selected.extend(products)
        coverage_mode = "selected_substances"

    if not selected:
        raise ValueError("Aucun produit BDPM correspondant à la sélection.")

    summaries = load_existing_document_summaries()
    progress_statuses = load_progress_statuses()
    completed = set(progress_statuses)
    completed.update(summaries)
    if args.retry_no_sections:
        completed.difference_update(
            cis
            for cis, status in progress_statuses.items()
            if status == "no_sections" and cis not in summaries
        )
    pending = [
        product for product in selected
        if product["cis"] not in completed
    ]
    print(
        f"Produits dans la sélection : {len(selected)}; "
        f"restants avant ce lot : {len(pending)}."
    )
    if args.max_products is not None:
        pending = pending[:args.max_products]

    retrieved_at = datetime.now(timezone.utc).isoformat()
    imported_this_run = 0
    attempted_this_run = 0
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with (
        OUTPUT_PATH.open("a", encoding="utf-8") as output_file,
        PROGRESS_PATH.open("a", encoding="utf-8") as progress_file,
    ):
        for product in pending:
            page_html, url = fetch_rcp_page(product["cis"])
            document = make_rcp_document(
                product,
                page_html,
                url,
                retrieved_at,
                request_delay=args.delay_seconds,
            )
            status = "imported" if document else "no_sections"
            if document:
                output_file.write(
                    json.dumps(document, ensure_ascii=False) + "\n"
                )
                output_file.flush()
                metadata = document["metadata"]
                summaries[product["cis"]] = {
                    "cis": product["cis"],
                    "name": document["name"],
                    "available_sections": metadata["available_sections"],
                    "source_url": metadata["source_url"],
                    "rcp_updated_at": metadata["rcp_updated_at"],
                }
                imported_this_run += 1
            else:
                print(
                    f"Rubriques RCP ciblées absentes : "
                    f"{product['cis']} ({product['name']})"
                )
            progress_file.write(json.dumps({
                "cis": product["cis"],
                "status": status,
                "attempted_at": datetime.now(timezone.utc).isoformat(),
            }) + "\n")
            progress_file.flush()
            attempted_this_run += 1
            completed.add(product["cis"])
            progress_statuses[product["cis"]] = status
            if attempted_this_run % 25 == 0:
                remaining = sum(
                    item["cis"] not in completed for item in selected
                )
                print(
                    f"Traités : {attempted_this_run} dans ce lot ; "
                    f"restants : {remaining}."
                )
            if args.delay_seconds:
                time.sleep(args.delay_seconds)

    remaining_count = sum(
        product["cis"] not in completed for product in selected
    )
    metadata = {
        "source_name": "Base de données publique des médicaments (BDPM)",
        "source_url": SOURCE_BASE_URL,
        "retrieved_at": retrieved_at,
        "coverage_mode": coverage_mode,
        "requested_substances": args.substance or [],
        "limit_per_substance": (
            args.limit_per_substance if args.substance else None
        ),
        "target_product_count": len(selected),
        "attempted_product_count": len(selected) - remaining_count,
        "remaining_product_count": remaining_count,
        "complete": remaining_count == 0,
        "products_without_target_sections": sum(
            progress_statuses.get(product["cis"]) == "no_sections"
            for product in selected
        ),
        "imported_this_run": imported_this_run,
        "attempted_this_run": attempted_this_run,
        "document_count": len(summaries),
        "documents": sorted(
            summaries.values(),
            key=lambda item: item["cis"],
        ),
        "excluded_section": (
            "La rubrique 4.2 (posologie) n'est pas indexée pour éviter "
            "toute recommandation posologique personnalisée."
        ),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"RCP importés dans ce lot : {imported_this_run}; "
        f"produits traités : {attempted_this_run}; "
        f"restants : {remaining_count}."
    )
    print(f"Documents : {OUTPUT_PATH}")
    print(f"Métadonnées : {METADATA_PATH}")


if __name__ == "__main__":
    main()
