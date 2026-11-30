using System.Runtime.InteropServices;
using System.Text;

namespace SallyIsland;

internal static class WindowsText
{
    private const uint UnicodeText = 13;
    private const uint Moveable = 2;
    private const uint KeyboardInput = 1;
    private const uint Unicode = 4;
    private const uint KeyUp = 2;
    private static readonly int[] Modifiers = [0x10, 0x11, 0x12, 0x5B, 0x5C];

    [StructLayout(LayoutKind.Sequential)]
    private struct Key
    {
        public ushort VirtualKey, Scan;
        public uint Flags, Time;
        public nuint Extra;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Mouse
    {
        public int X, Y;
        public uint Data, Flags, Time;
        public nuint Extra;
    }

    [StructLayout(LayoutKind.Explicit)]
    private struct InputData
    {
        [FieldOffset(0)] public Key Key;
        [FieldOffset(0)] public Mouse Mouse;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Input
    {
        public uint Type;
        public InputData Data;
    }

    [DllImport("user32.dll")] private static extern nint GetForegroundWindow();
    [DllImport("user32.dll")] private static extern short GetAsyncKeyState(int key);
    [DllImport("user32.dll")] private static extern uint SendInput(uint count, Input[] inputs, int size);
    [DllImport("user32.dll")] private static extern bool OpenClipboard(nint owner);
    [DllImport("user32.dll")] private static extern bool CloseClipboard();
    [DllImport("user32.dll")] private static extern bool EmptyClipboard();
    [DllImport("user32.dll")] private static extern nint SetClipboardData(uint type, nint memory);
    [DllImport("kernel32.dll")] private static extern nint GlobalAlloc(uint flags, nuint bytes);
    [DllImport("kernel32.dll")] private static extern nint GlobalLock(nint memory);
    [DllImport("kernel32.dll")] private static extern bool GlobalUnlock(nint memory);
    [DllImport("kernel32.dll")] private static extern nint GlobalFree(nint memory);

    public static bool ModifiersPressed() => Modifiers.Any(key => GetAsyncKeyState(key) < 0);

    public static bool Insert(nint target, string text)
    {
        var size = Marshal.SizeOf<Input>();
        for (var offset = 0; offset < text.Length;)
        {
            if (GetForegroundWindow() != target || ModifiersPressed())
                return false;

            var count = Math.Min(128, text.Length - offset);
            if (offset + count < text.Length && char.IsHighSurrogate(text[offset + count - 1]))
                count--;
            var inputs = new Input[2 * count];
            for (var i = 0; i < count; i++)
            {
                var key = new Key { Scan = text[offset + i], Flags = Unicode };
                inputs[2 * i] = new Input { Type = KeyboardInput, Data = new InputData { Key = key } };
                key.Flags |= KeyUp;
                inputs[2 * i + 1] = new Input { Type = KeyboardInput, Data = new InputData { Key = key } };
            }

            if (SendInput((uint)inputs.Length, inputs, size) != inputs.Length)
                return false;
            offset += count;
        }
        return true;
    }

    public static bool Copy(nint owner, string text)
    {
        var bytes = Encoding.Unicode.GetBytes(text + '\0');
        var memory = GlobalAlloc(Moveable, (nuint)bytes.Length);
        if (memory == 0)
            return false;
        try
        {
            var pointer = GlobalLock(memory);
            if (pointer == 0)
                return false;
            try
            {
                Marshal.Copy(bytes, 0, pointer, bytes.Length);
            }
            finally
            {
                GlobalUnlock(memory);
            }

            for (var attempt = 0; attempt < 20; attempt++)
            {
                if (!OpenClipboard(owner))
                {
                    Thread.Sleep(50);
                    continue;
                }

                try
                {
                    if (!EmptyClipboard() || SetClipboardData(UnicodeText, memory) == 0)
                        return false;
                    memory = 0;
                    return true;
                }
                finally
                {
                    CloseClipboard();
                }
            }
            return false;
        }
        finally
        {
            if (memory != 0)
                GlobalFree(memory);
        }
    }
}
