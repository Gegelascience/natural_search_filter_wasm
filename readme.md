## prerequis

rustup target add wasm32-unknown-unknown
cargo install wasm-pack --locked


## compilation
wasm-pack build --target web --release
