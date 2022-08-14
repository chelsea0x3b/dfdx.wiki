All you have to do is not insert a tape into the input tensor. I.e. **DON'T call `.trace()`**

See [Is-NoTape-&-NoneTape-equivalent-to-torch.no_grad()](https://github.com/coreylowman/dfdx/wiki/Is-NoTape-&-NoneTape-equivalent-to-torch.no_grad()%3F) for more info.