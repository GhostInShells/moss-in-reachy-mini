from ghoshell_moss import PyChannel

foo = PyChannel(name='foo')

@foo.build.command()
async def add(a: int, b: int):
    return a + b