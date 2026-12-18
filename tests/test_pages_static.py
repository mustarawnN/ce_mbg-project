# Sayfaların kod bütünlüğü: Streamlit sayfaları import edilemediği (çalıştırılınca arayüz kuran
# dosyalar oldukları) ve dosya yükleme AppTest ile canlandırılamadığı için bazı yollar hiç
# çalıştırılamıyor. O yollarda "tanımsız isim" hatası ancak kullanıcı karşısında ortaya çıkıyor
# (bir keresinde çıktı: ilerleme çubuğu fonksiyona taşınınca geride kalan 'bar' adı).
# Bu test sayfa dosyalarını çalıştırmadan okur ve ana gövdede tanımlanmamış isim kullanılmış mı bakar.
# Sorumlu: Vahit

import ast
import builtins
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
PAGES = sorted(APP.glob("*.py")) + sorted((APP / "pages").glob("*.py"))


def _bound_names(node) -> set[str]:
    """Bir gövdede (fonksiyon/sınıf içlerine GİRMEDEN) tanımlanan isimler."""
    names: set[str] = set()

    def walk(n, top: bool):
        for child in ast.iter_child_nodes(n):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(child.name)                       # adı görünür, gövdesi ayrı kapsam
                continue
            if isinstance(child, ast.Lambda):
                continue
            if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                names.add(child.id)
            elif isinstance(child, ast.alias):
                names.add((child.asname or child.name).split(".")[0])
            elif isinstance(child, ast.ExceptHandler) and child.name:
                names.add(child.name)
            walk(child, False)

    walk(node, True)
    return names


def _loaded_names(node) -> list[ast.Name]:
    """Ana gövdede okunan isimler (fonksiyon/sınıf içleri hariç)."""
    found: list[ast.Name] = []

    def walk(n):
        for child in ast.iter_child_nodes(n):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                found.append(child)
            walk(child)

    walk(node)
    return found


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_page_uses_no_undefined_name(page):
    tree = ast.parse(page.read_text(encoding="utf-8"), filename=str(page))
    known = _bound_names(tree) | set(dir(builtins)) | {"__file__", "__name__", "__doc__"}
    missing = sorted({n.id: n.lineno for n in _loaded_names(tree) if n.id not in known}.items())
    assert not missing, (
        f"{page.name}: ana gövdede tanımsız isim kullanılmış -> "
        + ", ".join(f"{ad} (satır {satir})" for ad, satir in missing)
    )
