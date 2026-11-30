using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Threading;
using Microsoft.Win32;

namespace SallyIsland;

public partial class Island : Window
{
    private const int MouseActivate = 0x21;
    private const int NoActivate = 3;
    private readonly DispatcherTimer focusTimer = new() { Interval = TimeSpan.FromMilliseconds(100) };
    private Process? engine;
    private nint handle;
    private nint previousWindow;
    private nint recordingWindow;
    private bool ready;
    private bool recording;
    private double previousLevel;
    private bool processing;
    private bool recordPending;
    private bool expanded;
    private int transition;
    private bool morphing;
    private bool closing;
    private Point? restingPosition;
    private Point dragPointer;
    private Point dragOrigin;
    private bool copying;
    private static readonly string PositionFile = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "SallySpeech", "island-position.json");

    [DllImport("user32.dll")] private static extern nint GetForegroundWindow();
    [DllImport("user32.dll")] private static extern bool SetForegroundWindow(nint window);
    [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(nint window, out uint process);

    public Island() => InitializeComponent();

    private void Position()
    {
        var position = FitPosition(Width, Height);
        Left = position.X;
        Top = position.Y;
    }

    private Point FitPosition(double width, double height)
    {
        var position = restingPosition ?? new Point(Left, Top);
        var left = SystemParameters.VirtualScreenLeft;
        var top = SystemParameters.VirtualScreenTop;
        return new Point(
            Math.Clamp(position.X, left, Math.Max(left, left + SystemParameters.VirtualScreenWidth - width)),
            Math.Clamp(position.Y, top, Math.Max(top, top + SystemParameters.VirtualScreenHeight - height)));
    }

    private void LoadPosition()
    {
        var work = SystemParameters.WorkArea;
        restingPosition = new Point(work.Right - Width - 16, work.Bottom - Height - 16);
        try
        {
            if (File.Exists(PositionFile)
                && JsonSerializer.Deserialize<double[]>(File.ReadAllText(PositionFile)) is [var x, var y]
                && double.IsFinite(x) && double.IsFinite(y))
                restingPosition = new Point(x, y);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException)
        {
            Debug.WriteLine(error.Message);
        }
    }

    private void BeginDrag(object sender, MouseButtonEventArgs e)
    {
        if (morphing)
            SettlePanel();
        var grip = (UIElement)sender;
        dragPointer = GetPointer(e);
        dragOrigin = new Point(Left, Top);
        e.Handled = grip.CaptureMouse();
    }

    private Point GetPointer(MouseEventArgs e)
    {
        var screen = PointToScreen(e.GetPosition(this));
        return PresentationSource.FromVisual(this)!.CompositionTarget!.TransformFromDevice.Transform(screen);
    }

    private void MoveDrag(object sender, MouseEventArgs e)
    {
        if (!((UIElement)sender).IsMouseCaptured || e.LeftButton != MouseButtonState.Pressed)
            return;
        restingPosition = dragOrigin + (GetPointer(e) - dragPointer);
        Position();
        e.Handled = true;
    }

    private void EndDrag(object sender, MouseButtonEventArgs e)
    {
        ((UIElement)sender).ReleaseMouseCapture();
        e.Handled = true;
    }

    private void FinishDrag(object sender, MouseEventArgs e)
    {
        restingPosition = new Point(Left, Top);
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(PositionFile)!);
            File.WriteAllText(PositionFile, JsonSerializer.Serialize(new[] { Left, Top }));
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Debug.WriteLine(error.Message);
        }
    }

    private void Start(object sender, RoutedEventArgs e)
    {
        LoadPosition();
        Position();
        handle = new WindowInteropHelper(this).Handle;
        HwndSource.FromHwnd(handle)?.AddHook(FilterMessage);
        RememberForeground();
        focusTimer.Tick += (_, _) => RememberForeground();
        focusTimer.Start();

        if (Environment.GetCommandLineArgs().Contains("--preview"))
        {
            ready = true;
            Record.IsEnabled = true;
            ShowStatus("Готово");
            return;
        }

        var script = Path.Combine(AppContext.BaseDirectory, "speech_engine.py");
        var info = new ProcessStartInfo("python")
        {
            WorkingDirectory = Path.GetDirectoryName(script)!,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            StandardInputEncoding = new UTF8Encoding(false),
            StandardOutputEncoding = Encoding.UTF8
        };
        info.ArgumentList.Add("-u");
        info.ArgumentList.Add(script);
        info.Environment["PYTHONUTF8"] = "1";

        try
        {
            engine = Process.Start(info);
            if (engine is null)
                ShowStatus("Python не запустился", true);
            else
                _ = ReadEngine(engine);
        }
        catch (Win32Exception error)
        {
            ShowStatus(error.Message, true);
        }
    }

    private nint FilterMessage(nint hwnd, int message, nint wParam, nint lParam, ref bool handled)
    {
        if (message == MouseActivate && !expanded)
        {
            handled = true;
            return NoActivate;
        }
        return 0;
    }

    private void RememberForeground()
    {
        var foreground = GetForegroundWindow();
        if (foreground == 0 || foreground == handle)
            return;
        GetWindowThreadProcessId(foreground, out var owner);
        if (owner != Environment.ProcessId)
            previousWindow = foreground;
    }

    private async Task ReadEngine(Process process)
    {
        try
        {
            while (!closing && await process.StandardOutput.ReadLineAsync() is { } line)
            {
                using var message = JsonDocument.Parse(line);
                Receive(message.RootElement.GetProperty("event").GetString(),
                        message.RootElement.GetProperty("value"));
            }
        }
        catch (Exception error) when (error is IOException or JsonException)
        {
            if (!closing)
                ShowStatus(error.Message, true);
        }
        if (!closing)
        {
            ready = false;
            Record.IsEnabled = false;
            ShowStatus("Движок распознавания отключён", true);
        }
    }

    private void Receive(string? kind, JsonElement value)
    {
        switch (kind)
        {
            case "ready":
                ready = true;
                Record.IsEnabled = true;
                ShowStatus("Готово");
                break;
            case "status": ShowStatus(value.GetString()!); break;
            case "error":
                recordPending = false;
                Record.IsEnabled = ready && !processing;
                ShowStatus(value.GetString()!, true);
                break;
            case "recording": SetRecording(value.GetBoolean()); break;
            case "processing":
                processing = value.GetBoolean();
                Record.IsEnabled = ready && !processing;
                RecordDot.Opacity = processing ? .35 : 1;
                break;
            case "wave":
                if (recording)
                    UpdateMeter(value.GetDouble());
                break;
            case "hotkey": ToggleRecording(this, new RoutedEventArgs()); break;
            case "exit": Close(); break;
            case "transcript": Transcript.Text = value.GetString(); break;
            case "append":
                Transcript.AppendText((Transcript.Text.Length == 0 ? "" : Environment.NewLine) + value.GetString());
                Transcript.ScrollToEnd();
                break;
            case "file":
                var name = value.GetString();
                FileLabel.Text = string.IsNullOrEmpty(name) ? "Открыть или перетащить аудио / видео" : name;
                break;
            case "paste":
                var text = value.GetString()!;
                Dispatcher.InvokeAsync(() => { _ = Paste(text); }, DispatcherPriority.Background);
                break;
        }
    }

    private void ShowStatus(string text, bool error = false)
    {
        Status.Text = text;
        Status.Foreground = error ? Brushes.LightCoral : Brushes.WhiteSmoke;
    }

    private bool Send(string action, string? value = null)
    {
        if (!ready || engine is null || engine.HasExited)
            return false;
        try
        {
            engine.StandardInput.WriteLine(JsonSerializer.Serialize(new { action, value }));
            engine.StandardInput.Flush();
            return true;
        }
        catch (IOException)
        {
            ShowStatus("Движок распознавания отключён", true);
            return false;
        }
    }

    private void ToggleRecording(object sender, RoutedEventArgs e)
    {
        if (!ready || processing || recordPending)
            return;
        if (!recording)
        {
            RememberForeground();
            recordingWindow = previousWindow;
        }
        if (engine is null)
        {
            SetRecording(!recording);
            ShowStatus(recording ? "Слушаю…" : "Готово");
        }
        else
            recordPending = Send("record");
    }

    private void SetRecording(bool active)
    {
        recordPending = false;
        recording = active;
        previousLevel = 0;
        UpdateMeter(0);
        Meter.Visibility = active ? Visibility.Visible : Visibility.Collapsed;
        RecordDot.Visibility = active ? Visibility.Collapsed : Visibility.Visible;
        AutomationPropertiesForRecord(active);
    }

    private void UpdateMeter(double level)
    {
        BarOne.Height = 3 + 17 * (.45 * level + .55 * previousLevel);
        BarTwo.Height = 5 + 20 * level;
        BarThree.Height = 3 + 13 * (.8 * level + .2 * previousLevel);
        previousLevel = level;
    }

    private void AutomationPropertiesForRecord(bool active)
    {
        var name = active ? "Остановить запись" : "Начать запись";
        System.Windows.Automation.AutomationProperties.SetName(Record, name);
        Record.ToolTip = name + " · Правый Ctrl";
    }

    private void TogglePanel(object sender, RoutedEventArgs e) => Expand(!expanded);

    private void Expand(bool open)
    {
        if (expanded == open)
            return;
        var currentShape = IslandClip.Rect;
        var currentPosition = new Point(Left + IslandOffset.X, Top + IslandOffset.Y);
        var currentOpacity = Panel.Opacity;
        var currentTransition = ++transition;
        morphing = true;
        expanded = open;
        Chevron.RenderTransformOrigin = new Point(.5, .5);
        Chevron.RenderTransform = new RotateTransform(open ? 180 : 0);

        // Keep the HWND at the expanded size while the inner shape moves.
        Width = 354;
        Height = 246;
        Position();
        var target = open ? new Point(Left, Top) : FitPosition(208, 40);
        var shape = open ? new Rect(0, 0, 354, 246) : new Rect(0, 0, 208, 40);
        var duration = TimeSpan.FromMilliseconds(open ? 270 : 220);
        var ease = new CubicEase { EasingMode = EasingMode.EaseInOut };
        DoubleAnimation Tween(double from, double to) => new(from, to, duration) { EasingFunction = ease };

        Panel.Visibility = Visibility.Visible;
        Panel.IsHitTestVisible = open;
        Header.BeginAnimation(WidthProperty, Tween(currentShape.Width, shape.Width));
        IslandOffset.BeginAnimation(TranslateTransform.XProperty, Tween(currentPosition.X - Left, target.X - Left));
        IslandOffset.BeginAnimation(TranslateTransform.YProperty, Tween(currentPosition.Y - Top, target.Y - Top));
        Panel.BeginAnimation(OpacityProperty, Tween(currentOpacity, open ? 1 : 0));
        var reveal = new RectAnimation(currentShape, shape, duration) { EasingFunction = ease };
        reveal.Completed += (_, _) =>
        {
            if (currentTransition == transition && !closing)
                SettlePanel();
        };
        IslandClip.BeginAnimation(RectangleGeometry.RectProperty, reveal);
    }

    private void SettlePanel()
    {
        transition++;
        morphing = false;
        Width = expanded ? 354 : 208;
        Height = expanded ? 246 : 40;
        Position();
        IslandClip.BeginAnimation(RectangleGeometry.RectProperty, null);
        IslandClip.Rect = new Rect(0, 0, Width, Height);
        IslandOffset.BeginAnimation(TranslateTransform.XProperty, null);
        IslandOffset.BeginAnimation(TranslateTransform.YProperty, null);
        Header.BeginAnimation(WidthProperty, null);
        Header.Width = Width;
        Panel.BeginAnimation(OpacityProperty, null);
        Panel.Opacity = expanded ? 1 : 0;
        Panel.Visibility = expanded ? Visibility.Visible : Visibility.Collapsed;
    }

    private void ChooseFile(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog
        {
            Title = "Выберите аудио или видео",
            Filter = "Медиафайлы|*.mp3;*.wav;*.m4a;*.aac;*.ogg;*.flac;*.opus;*.mp4;*.mkv;*.avi;*.mov;*.webm;*.3gp|Все файлы|*.*"
        };
        if (picker.ShowDialog(this) == true)
            SubmitFile(picker.FileName);
    }

    private void DragFile(object sender, DragEventArgs e)
    {
        e.Effects = e.Data.GetDataPresent(DataFormats.FileDrop) ? DragDropEffects.Copy : DragDropEffects.None;
        e.Handled = true;
    }

    private void DropFile(object sender, DragEventArgs e)
    {
        if (e.Data.GetData(DataFormats.FileDrop) is string[] { Length: > 0 } files)
            SubmitFile(files[0]);
    }

    private void SubmitFile(string path)
    {
        if (!Send("file", path))
            ShowStatus("Движок ещё недоступен", true);
    }

    private async void CopyText(object sender, RoutedEventArgs e)
    {
        var text = Transcript.Text;
        if (copying || text.Length == 0)
            return;
        copying = true;
        try
        {
            var copied = await Task.Run(() => WindowsText.Copy(handle, text));
            if (!closing)
                ShowStatus(copied ? "Текст скопирован" : "Не удалось скопировать · выделите текст в меню", !copied);
        }
        finally
        {
            copying = false;
        }
    }

    private void SaveText(object sender, RoutedEventArgs e)
    {
        if (Transcript.Text.Length == 0)
            return;
        var picker = new SaveFileDialog { FileName = "transcript.txt", Filter = "Текст|*.txt" };
        if (picker.ShowDialog(this) != true)
            return;
        try
        {
            File.WriteAllText(picker.FileName, Transcript.Text);
            ShowStatus("Текст сохранён");
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            ShowStatus(error.Message, true);
        }
    }

    private async Task Paste(string text)
    {
        var target = recordingWindow;
        if (target == 0)
            return;
        if (GetForegroundWindow() != target)
        {
            SetForegroundWindow(target);
            await Task.Delay(60);
        }

        for (var attempt = 0; attempt < 40 && WindowsText.ModifiersPressed(); attempt++)
        {
            if (closing || GetForegroundWindow() != target)
                break;
            await Task.Delay(25);
        }

        if (closing)
            return;
        var inserted = await Task.Run(() => WindowsText.Insert(target, text));
        if (!inserted && !closing)
            ShowStatus("Не удалось вставить · текст в меню", true);
    }

    private void HandleKey(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Escape)
        {
            Expand(false);
            e.Handled = true;
        }
    }

    private void Exit(object sender, RoutedEventArgs e) => Close();

    private void Shutdown(object? sender, EventArgs e)
    {
        closing = true;
        focusTimer.Stop();
        if (engine is null)
            return;
        engine.StandardInput.Close();
        if (!engine.WaitForExit(800))
            engine.Kill(entireProcessTree: true);
        engine.Dispose();
    }
}
