document.addEventListener('DOMContentLoaded', () => {
  const toggle = document.getElementById('darkModeToggle');
  if (toggle) {
    toggle.addEventListener('click', () => {
      document.body.classList.toggle('light-mode');
      const icon = toggle.querySelector('i');
      if (document.body.classList.contains('light-mode')) {
        icon.className = 'fa-solid fa-moon';
      } else {
        icon.className = 'fa-solid fa-sun';
      }
    });
  }

  const searchInput = document.getElementById('customerSearch');
  const tableRows = document.querySelectorAll('[data-customer-row]');
  if (searchInput && tableRows.length) {
    searchInput.addEventListener('input', (event) => {
      const term = event.target.value.toLowerCase();
      tableRows.forEach((row) => {
        const text = row.textContent.toLowerCase();
        row.style.display = text.includes(term) ? '' : 'none';
      });
    });
  }

  const forms = document.querySelectorAll('form');
  forms.forEach((form) => {
    form.addEventListener('submit', () => {
      const overlay = document.getElementById('spinnerOverlay');
      if (overlay) {
        overlay.classList.add('show');
      }
    });
  });
});
