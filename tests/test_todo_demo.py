from pathlib import Path


DEMO_DIR = Path("demos/todo-webapp")


def test_todo_demo_files_exist():
    assert (DEMO_DIR / "index.html").exists()
    assert (DEMO_DIR / "styles.css").exists()
    assert (DEMO_DIR / "app.js").exists()


def test_todo_demo_contains_expected_features():
    html = (DEMO_DIR / "index.html").read_text(encoding="utf-8")
    script = (DEMO_DIR / "app.js").read_text(encoding="utf-8")

    assert "todo-form" in html
    assert "filter-button" in html
    assert "localStorage" in script
    assert "remaining-count" in script
    assert "toggleTodo" in script
    assert "deleteTodo" in script
