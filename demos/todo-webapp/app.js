// 브라우저 로컬스토리지에 할 일 목록을 저장할 때 사용하는 고정 키
const STORAGE_KEY = "feedback-memory-todo-demo";

const form = document.querySelector("#todo-form");
const input = document.querySelector("#todo-input");
const list = document.querySelector("#todo-list");
const remainingCount = document.querySelector("#remaining-count");
const emptyState = document.querySelector("#empty-state");
const filterButtons = document.querySelectorAll(".filter-button");

let todos = loadTodos();
let activeFilter = "all";

function loadTodos() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY)) ?? [];
  } catch {
    // 저장값이 깨졌거나 JSON 파싱이 실패하면 빈 목록으로 안전하게 시작
    return [];
  }
}

function saveTodos() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(todos));
}

function addTodo(title) {
  todos = [
    {
      id: crypto.randomUUID(),
      title,
      completed: false,
      createdAt: new Date().toISOString(),
    },
    ...todos,
  ];
  saveTodos();
  renderTodos();
}

function toggleTodo(id) {
  todos = todos.map((todo) => {
    if (todo.id !== id) return todo;
    return { ...todo, completed: !todo.completed };
  });
  saveTodos();
  renderTodos();
}

function deleteTodo(id) {
  todos = todos.filter((todo) => todo.id !== id);
  saveTodos();
  renderTodos();
}

function filteredTodos() {
  // 현재 선택된 필터(all/active/completed)에 맞는 목록만 반환
  if (activeFilter === "active") {
    return todos.filter((todo) => !todo.completed);
  }
  if (activeFilter === "completed") {
    return todos.filter((todo) => todo.completed);
  }
  return todos;
}

function renderTodos() {
  // 화면에 보일 목록과 전체 남은 할 일 수(미완료 기준)를 분리해서 계산
  const visibleTodos = filteredTodos();
  const remaining = todos.filter((todo) => !todo.completed).length;
  remainingCount.textContent = String(remaining);
  emptyState.classList.toggle("visible", visibleTodos.length === 0);

  list.replaceChildren(
    ...visibleTodos.map((todo) => {
      const item = document.createElement("li");
      item.className = `todo-item${todo.completed ? " completed" : ""}`;

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = todo.completed;
      checkbox.setAttribute("aria-label", `${todo.title} 완료 상태 변경`);
      checkbox.addEventListener("change", () => toggleTodo(todo.id));

      const title = document.createElement("span");
      title.className = "todo-title";
      title.textContent = todo.title;

      const deleteButton = document.createElement("button");
      deleteButton.className = "delete-button";
      deleteButton.type = "button";
      deleteButton.textContent = "삭제";
      deleteButton.addEventListener("click", () => deleteTodo(todo.id));

      item.append(checkbox, title, deleteButton);
      return item;
    }),
  );
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const title = input.value.trim();
  if (!title) return;

  addTodo(title);
  input.value = "";
  input.focus();
});

filterButtons.forEach((button) => {
  button.addEventListener("click", () => {
    activeFilter = button.dataset.filter;
    filterButtons.forEach((target) => target.classList.toggle("active", target === button));
    renderTodos();
  });
});

renderTodos();
