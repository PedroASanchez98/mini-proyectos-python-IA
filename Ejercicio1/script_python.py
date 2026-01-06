import re
import csv
import pandas as pd

EMAIL_RE = re.compile(
    r"^[A-Za-z0-9._%+-]+@"          # local part
    r"[A-Za-z0-9.-]+\."            # domain + dot
    r"[A-Za-z]{2,}$"               # TLD
)

def is_valid_email(x: str) -> bool:
    if not isinstance(x, str):
        return False
    s = x.strip()
    if s.count("@") != 1:
        return False
    return EMAIL_RE.match(s) is not None

def parse_dates(series: pd.Series) -> pd.Series:
    """
    Intenta convertir múltiples formatos a datetime.
    Usamos dos pasadas para tolerar distintos separadores/formatos.
    """
    s = series.astype(str).str.strip()

    # 1ª pasada (ISO, yyyy-mm-dd, yyyy/mm/dd, yyyy.mm.dd suelen entrar aquí)
    d1 = pd.to_datetime(s, errors="coerce", dayfirst=False)

    # 2ª pasada (para casos tipo 15/02/2023)
    mask_fail = d1.isna()
    d2 = pd.to_datetime(s[mask_fail], errors="coerce", dayfirst=True)

    d1.loc[mask_fail] = d2
    return d1

def main(file_path: str, out_path: str = "clientes_limpios.csv") -> None:
    # --- Lectura tolerante del CSV (para líneas malformadas) ---
    bad_lines = []

    def bad_line_handler(line):
        bad_lines.append(line)
        return None  # skip

    df = pd.read_csv(
        file_path,
        encoding="utf-8",
        engine="python",            # más tolerante que el parser C
        on_bad_lines=bad_line_handler,
        quoting=csv.QUOTE_MINIMAL
    )

    initial_rows = len(df)

    # Normalizaciones suaves (strip)
    df["nombre"] = df["nombre"].astype(str).str.strip()
    df["email"] = df["email"].astype(str).str.strip()

    # ---- Reglas y contadores (por motivos) ----
    # Email válido
    email_valid_mask = df["email"].apply(is_valid_email)
    removed_email = (~email_valid_mask).sum()
    df = df[email_valid_mask].copy()

    # Edad numérica y no nula
    df["edad"] = pd.to_numeric(df["edad"], errors="coerce")
    age_valid_mask = df["edad"].notna()
    removed_age = (~age_valid_mask).sum()
    df = df[age_valid_mask].copy()

    # Fecha válida
    df["fecha_registro"] = parse_dates(df["fecha_registro"])
    date_valid_mask = df["fecha_registro"].notna()
    removed_date = (~date_valid_mask).sum()
    df = df[date_valid_mask].copy()

    # Duplicados por email (mantener el primero)
    before_dupes = len(df)
    df = df.drop_duplicates(subset=["email"], keep="first").copy()
    removed_dupes = before_dupes - len(df)

    # Formato ISO en salida
    df["fecha_registro"] = df["fecha_registro"].dt.strftime("%Y-%m-%d")

    # Reset índice y guardar
    df = df.reset_index(drop=True)
    df.to_csv(out_path, index=False, encoding="utf-8")

    final_rows = len(df)

    print("REPORTE DE LIMPIEZA")
    print(f"Filas iniciales (tras cargar CSV): {initial_rows}")
    print(f"Filas finales:                    {final_rows}")
    print("Eliminadas por motivo:")
    print(f"  - CSV malformado (líneas saltadas): {len(bad_lines)}")
    print(f"  - Email inválido/vacío:             {removed_email}")
    print(f"  - Edad inválida/vacía:              {removed_age}")
    print(f"  - Fecha inválida:                   {removed_date}")
    print(f"  - Duplicados (email):               {removed_dupes}")

    if bad_lines:
        print("\nEjemplo de línea malformada (primer caso):")
        print(bad_lines[0])

    print("\nVista previa:")
    print(df.head())

if __name__ == "__main__":
    # Ajusta esta ruta a tu archivo real
    file_path = r"ejercicio1-python.csv"
    main(file_path)
