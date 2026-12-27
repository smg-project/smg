const PAGE: usize = 4096;

const ASKS: usize = 1_024;

pub fn page_start_buffer<T>(n: usize) -> Vec<T> {
    let mut rejects = Vec::new();
    let mut buffer = Vec::<T>::with_capacity(n);
    for _ in 1..ASKS {
        if buffer.as_ptr().addr().is_multiple_of(PAGE) {
            break;
        }
        rejects.push(std::mem::replace(&mut buffer, Vec::with_capacity(n)));
    }
    assert!(
        buffer.as_ptr().addr().is_multiple_of(PAGE),
        "no buffer of {n} rows on a page's start in {ASKS} asks: a placed id is not timed elsewhere"
    );
    buffer
}
