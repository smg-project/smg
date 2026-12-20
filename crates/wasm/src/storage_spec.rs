wasmtime::component::bindgen!({
    path: "src/interface/storage",
    world: "storage-hook",
    imports: { default: async | trappable },
    exports: { default: async },
});
