## NoneTape (& OwnedTape)

These two structs are concrete implementations of the `Tape` trait. Inside of a tensor op or Module::forward call, if the tape inside the function is `NoneTape`, then that is equivalent to the op/forward call being wrapped in a `torch.no_grad()`. Similarly, if inside the tensor op/Module::forward call, the tape is an `OwnedTape`, then that is equivalent to `torch.with_grad()`.


## Tape in Module::forward

For most of the modules in nn, the input tensor has a generic `Tape`. This means that forward call is called for both `NoneTape`s and `OwnedTape`s.

If you wanted to specify `Module::forward` differently based on what the tape is - you can!

For example the following is an implementation of a module where no gradient tracking is enabled - this is the version of forward that gets called when the input has no tape!

```rust
impl Module<Tensor1D<5, NoneTape>> for MyModule {
    type Output = Tensor1D<5, NoneTape>;
    fn forward(&self, x: Tensor1D<5, NoneTape>) -> Self::Output {
         ...
    }
}
```

And here's the same thing but when gradients are being tracked:

```rust
impl Module<Tensor1D<5, OwnedTape>> for MyModule {
    type Output = Tensor1D<5, OwnedTape>;
    fn forward(&self, x: Tensor1D<5, OwnedTape>) -> Self::Output {
         ...
    }
}
```

For completeness here is the generic version:
```rust
impl<TAPE: Tape> Module<Tensor1D<5, TAPE>> for MyModule {
    type Output = Tensor1D<5, TAPE>;
    fn forward(&self, x: Tensor1D<5, TAPE>) -> Self::Output {
         ...
    }
}
```

## Tape in tensor_ops

A majority of the functions in tensor_ops accept a generic tensor (`T: Tensor<Dtype = f32>`). This means they don't care what the tape actually is. Instead they use the trait function from `Tape` to add a backward op.

However you can write a tensor op that DOES care about what the tape is. For example the dropout() function doesn't do anything if there's no tape. Here's how that function looks:

```rust
pub fn dropout<T: Tensor<Dtype = f32>, R: Rng>(t: T, p: f32, rng: &mut R) -> T {
    if !T::Tape::OWNS_TAPE {
        // This is the branch where `t` doesn't own the tape, so we don't have to drop out anything.
        t
    } else {
       // `t` owns the tape in this branch, so apply dropout randomly.
       ...
    }
```