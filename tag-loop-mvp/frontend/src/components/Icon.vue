<script setup>
defineProps({ name: { type: String, required: true }, size: { type: Number, default: 18 } });
const paths = {
  layers: 'm12 3 10 5-10 5L2 8z M2 12l10 5 10-5 M2 16l10 5 10-5',
  home: 'M3 3h7v8H3z M14 3h7v5h-7z M3 15h7v6H3z M14 12h7v9h-7z',
  training: 'm12 2 9 5v10l-9 5-9-5V7z M3 7l9 5 9-5 M12 12v10 M7.5 4.5l9 5',
  model: 'M12 6C9 4 6 4 2 5v14c4-1 7-1 10 1 3-2 6-2 10-1V5c-4-1-7-1-10 1v14',
  rules: 'M3 7h4m4 0h10M3 17h10m4 0h4 M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0 M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  plus: 'M12 5v14 M5 12h14',
  check: 'm5 12 4 4L19 6',
  upload: 'M12 16V3m-5 5 5-5 5 5 M4 14v6h16v-6',
  download: 'M12 3v12m-5-5 5 5 5-5 M4 15v5h16v-5',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  history: 'M3 11a9 9 0 1 1 2 7 M3 5v6h6 M12 7v5l4 2',
  file: 'M5 3h10l4 4v14H5z M14 3v5h5 M8 12h8 M8 16h8 M12 12v4',
  edit: 'M4 20l1-5L17 3l4 4L9 19z M14 6l4 4 M14 20h7',
  chevron: 'm9 6 6 6-6 6',
};
</script>
<template>
  <svg :width="size" :height="size" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path :d="paths[name]" /></svg>
</template>
