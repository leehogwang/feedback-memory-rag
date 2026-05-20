const STORAGE_KEY = "simple-todo-items";

const todoForm = document.querySelector("#todoForm");
const todoInput = document.querySelector("#todoInput");
const todoList = document.querySelector("#todoList");
const emptyState = document.querySelector("#emptyState");
const remainingCount = document.querySelector("#remainingCount");
const clearCompletedButton = document.querySelector("#clearCompleted");
const todayLabel = document.querySelector("#todayLabel");
const filterButtons = document.querySelectorAll(".filter-button");

let todos = loadTodos();
let currentFilter = "all";

// localStorage에 저장된 이전 할 일 목록을 읽어 앱 시작 상태를 만든다.
function loadTodos() {
  try {
    const savedTodos = localStorage.getItem(STORAGE_KEY);
    return savedTodos ? JSON.parse(savedTodos) : [];
  } catch {
    // 저장 데이터가 깨졌을 때 앱이 멈추지 않도록 빈 목록으로 다시 시작한다.
    return [];
  }
}

// 할 일이 바뀔 때마다 브라우저 저장소에 최신 목록을 덮어쓴다.
function saveTodos() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(todos));
}

// 브라우저가 crypto.randomUUID를 지원하지 않아도 파일 직접 실행이 깨지지 않게 ID를 만든다.
function createTodoId() {
  if (globalThis.crypto && typeof globalThis.crypto.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }

  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

// 화면에 추가할 새 할 일 객체의 기본 구조를 한곳에서 만든다.
function createTodo(title) {
  return {
    id: createTodoId(),
    title,
    completed: false,
    createdAt: new Date().toISOString(),
  };
}

// 현재 선택된 필터에 맞는 항목만 렌더링 대상으로 골라낸다.
function getVisibleTodos() {
  if (currentFilter === "active") {
    return todos.filter((todo) => !todo.completed);
  }

  if (currentFilter === "completed") {
    return todos.filter((todo) => todo.completed);
  }

  return todos;
}

// 목록 DOM을 매번 현재 상태 기준으로 다시 그려 필터/완료/삭제 결과를 즉시 반영한다.
function renderTodos() {
  const visibleTodos = getVisibleTodos();

  todoList.innerHTML = "";
  visibleTodos.forEach((todo) => {
    const item = document.createElement("li");
    item.className = `todo-item${todo.completed ? " is-completed" : ""}`;
    item.dataset.id = todo.id;

    const checkbox = document.createElement("input");
    checkbox.className = "todo-check";
    checkbox.type = "checkbox";
    checkbox.checked = todo.completed;
    checkbox.setAttribute("aria-label", `${todo.title} 완료 상태 변경`);

    const title = document.createElement("span");
    title.className = "todo-title";
    title.textContent = todo.title;

    const deleteButton = document.createElement("button");
    deleteButton.className = "delete-button";
    deleteButton.type = "button";
    deleteButton.textContent = "×";
    deleteButton.setAttribute("aria-label", `${todo.title} 삭제`);

    item.append(checkbox, title, deleteButton);
    todoList.append(item);
  });

  renderSummary(visibleTodos.length);
}

// 남은 개수, 빈 상태 문구, 완료 항목 정리 버튼 상태를 같이 갱신한다.
function renderSummary(visibleCount) {
  const activeCount = todos.filter((todo) => !todo.completed).length;
  const completedCount = todos.length - activeCount;

  remainingCount.textContent = `남은 할 일 ${activeCount}개`;
  emptyState.textContent = getEmptyMessage();
  emptyState.classList.toggle("is-visible", visibleCount === 0);
  clearCompletedButton.disabled = completedCount === 0;
}

// 필터별로 빈 목록일 때 보여줄 문장을 다르게 만든다.
function getEmptyMessage() {
  if (currentFilter === "active") {
    return "진행 중인 할 일이 없습니다.";
  }

  if (currentFilter === "completed") {
    return "완료한 할 일이 없습니다.";
  }

  return "아직 등록된 할 일이 없습니다.";
}

// 사용자가 누른 필터 버튼을 활성 상태로 표시하고 목록을 다시 그린다.
function setFilter(nextFilter) {
  currentFilter = nextFilter;

  filterButtons.forEach((button) => {
    const isActive = button.dataset.filter === currentFilter;
    button.classList.toggle("is-active", isActive);
    button.setAttribute("aria-pressed", String(isActive));
  });

  renderTodos();
}

// 오늘 날짜 배지는 고정 텍스트 대신 사용자의 현재 날짜 기준으로 표시한다.
function setTodayLabel() {
  const formatter = new Intl.DateTimeFormat("ko-KR", {
    month: "short",
    day: "numeric",
    weekday: "short",
  });

  todayLabel.textContent = formatter.format(new Date());
}

todoForm.addEventListener("submit", (event) => {
  event.preventDefault();

  const title = todoInput.value.trim();
  if (!title) {
    todoInput.focus();
    return;
  }

  todos.unshift(createTodo(title));
  todoInput.value = "";
  saveTodos();
  renderTodos();
});

todoList.addEventListener("change", (event) => {
  if (!event.target.matches(".todo-check")) {
    return;
  }

  const item = event.target.closest(".todo-item");
  todos = todos.map((todo) =>
    todo.id === item.dataset.id ? { ...todo, completed: event.target.checked } : todo,
  );
  saveTodos();
  renderTodos();
});

todoList.addEventListener("click", (event) => {
  if (!event.target.matches(".delete-button")) {
    return;
  }

  const item = event.target.closest(".todo-item");
  todos = todos.filter((todo) => todo.id !== item.dataset.id);
  saveTodos();
  renderTodos();
});

clearCompletedButton.addEventListener("click", () => {
  todos = todos.filter((todo) => !todo.completed);
  saveTodos();
  renderTodos();
});

filterButtons.forEach((button) => {
  button.addEventListener("click", () => setFilter(button.dataset.filter));
});

setTodayLabel();
setFilter(currentFilter);
