const STORAGE_KEY = "without-rag-todos";

// 화면에 보여줄 우선순위 값과 저장되는 내부 값을 분리해 둔다.
const priorityLabels = {
  high: "높음",
  normal: "보통",
  low: "낮음",
};

// 앱의 현재 상태는 이 객체 하나에서 관리하고, 변경 뒤에는 다시 렌더링한다.
const state = {
  todos: loadTodos(),
  filter: "all",
  search: "",
};

// DOM 요소를 처음에 모아두면 이후 이벤트와 렌더링 코드가 같은 참조를 재사용할 수 있다.
const elements = {
  form: document.querySelector("#todoForm"),
  input: document.querySelector("#todoInput"),
  priority: document.querySelector("#priorityInput"),
  list: document.querySelector("#todoList"),
  template: document.querySelector("#todoTemplate"),
  emptyState: document.querySelector("#emptyState"),
  remainingCount: document.querySelector("#remainingCount"),
  filterButtons: document.querySelectorAll(".filter-button"),
  searchInput: document.querySelector("#searchInput"),
  clearCompleted: document.querySelector("#clearCompleted"),
};

elements.form.addEventListener("submit", (event) => {
  event.preventDefault();

  const title = elements.input.value.trim();
  if (!title) {
    return;
  }

  // 새 항목은 최신 일이 위에 보이도록 배열 앞쪽에 추가한다.
  state.todos.unshift({
    id: crypto.randomUUID(),
    title,
    priority: elements.priority.value,
    completed: false,
    createdAt: new Date().toISOString(),
  });

  elements.form.reset();
  elements.input.focus();
  persistAndRender();
});

elements.filterButtons.forEach((button) => {
  button.addEventListener("click", () => {
    // 필터 버튼은 상태만 바꾸고, 실제 목록 계산은 render()에서 한 번에 처리한다.
    state.filter = button.dataset.filter;
    render();
  });
});

elements.searchInput.addEventListener("input", (event) => {
  state.search = event.target.value.trim().toLowerCase();
  render();
});

elements.clearCompleted.addEventListener("click", () => {
  // 완료 항목만 제외한 새 배열을 만들어 저장한다.
  state.todos = state.todos.filter((todo) => !todo.completed);
  persistAndRender();
});

render();

function loadTodos() {
  try {
    // localStorage 데이터가 깨진 경우에도 앱이 멈추지 않도록 빈 목록으로 시작한다.
    const savedTodos = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    return Array.isArray(savedTodos) ? savedTodos : [];
  } catch {
    return [];
  }
}

function saveTodos() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state.todos));
}

function persistAndRender() {
  saveTodos();
  render();
}

function render() {
  const visibleTodos = getVisibleTodos();
  const remainingCount = state.todos.filter((todo) => !todo.completed).length;

  // 현재 상태를 기준으로 카운터, 빈 상태, 목록, 필터 버튼 상태를 모두 갱신한다.
  elements.remainingCount.textContent = remainingCount;
  elements.emptyState.hidden = visibleTodos.length > 0;
  elements.list.replaceChildren(...visibleTodos.map(createTodoItem));

  elements.filterButtons.forEach((button) => {
    const isActive = button.dataset.filter === state.filter;
    button.classList.toggle("active", isActive);
    button.setAttribute("aria-pressed", String(isActive));
  });
}

function getVisibleTodos() {
  return state.todos.filter((todo) => {
    // 상태 필터와 검색어 조건을 동시에 만족하는 항목만 화면에 보여준다.
    const matchesFilter =
      state.filter === "all" ||
      (state.filter === "active" && !todo.completed) ||
      (state.filter === "completed" && todo.completed);
    const matchesSearch = todo.title.toLowerCase().includes(state.search);

    return matchesFilter && matchesSearch;
  });
}

function createTodoItem(todo) {
  const fragment = elements.template.content.cloneNode(true);
  const item = fragment.querySelector(".todo-item");
  const checkbox = fragment.querySelector(".todo-check");
  const title = fragment.querySelector(".todo-title");
  const meta = fragment.querySelector(".todo-meta");
  const deleteButton = fragment.querySelector(".delete-button");

  item.classList.toggle("completed", todo.completed);
  item.classList.add(`priority-${todo.priority}`);
  checkbox.checked = todo.completed;
  title.textContent = todo.title;
  meta.textContent = `우선순위 ${priorityLabels[todo.priority]} · ${formatDate(todo.createdAt)}`;

  checkbox.addEventListener("change", () => {
    // 체크박스 변경은 해당 todo 객체의 완료 여부만 바꾼 뒤 저장한다.
    todo.completed = checkbox.checked;
    persistAndRender();
  });

  deleteButton.addEventListener("click", () => {
    // 삭제 버튼이 눌린 항목의 id만 제외하고 목록을 다시 만든다.
    state.todos = state.todos.filter((itemTodo) => itemTodo.id !== todo.id);
    persistAndRender();
  });

  return item;
}

function formatDate(value) {
  return new Intl.DateTimeFormat("ko-KR", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(value));
}
