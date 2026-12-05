using System.IO;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

namespace Oblivion;

public partial class MainWindow : Window
{
    private const string ApiBase = "https://oblivion-chat-api.melodystryx.workers.dev";
    private static readonly HttpClient Http = new() { Timeout = Timeout.InfiniteTimeSpan };
    private readonly List<ChatMessage> _history = [];
    private readonly string _historyPath = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Oblivion", "conversation.json");
    private CancellationTokenSource? _requestCancellation;
    private bool _isSending;

    public MainWindow()
    {
        InitializeComponent();
        LoadHistory();
        _ = CheckServiceAsync();
        MessageInput.Focus();
    }

    private async Task CheckServiceAsync()
    {
        try
        {
            using var response = await Http.GetAsync($"{ApiBase}/health");
            response.EnsureSuccessStatusCode();
            SetStatus("Online", true);
        }
        catch
        {
            SetStatus("Offline", false);
        }
    }

    private void LoadHistory()
    {
        try
        {
            if (!File.Exists(_historyPath)) return;
            var saved = JsonSerializer.Deserialize<List<ChatMessage>>(File.ReadAllText(_historyPath));
            if (saved is null) return;
            _history.AddRange(saved);
            foreach (var message in _history)
                AddBubble(message.Role, message.Content);
        }
        catch
        {
            AddBubble("assistant", "I couldn't read the previous conversation. Your original history file has been left untouched.");
        }
    }

    private void SaveHistory()
    {
        try
        {
            var directory = Path.GetDirectoryName(_historyPath)!;
            Directory.CreateDirectory(directory);
            var temporary = _historyPath + ".tmp";
            File.WriteAllText(temporary, JsonSerializer.Serialize(_history));
            File.Move(temporary, _historyPath, true);
        }
        catch (Exception ex)
        {
            SetStatus("History save failed", false);
            System.Diagnostics.Debug.WriteLine(ex);
        }
    }

    private TextBlock AddBubble(string role, string content)
    {
        var isUser = role == "user";
        var wrapper = new StackPanel
        {
            HorizontalAlignment = isUser ? HorizontalAlignment.Right : HorizontalAlignment.Left,
            MaxWidth = 760,
            Margin = new Thickness(0, 0, 0, 14)
        };
        wrapper.Children.Add(new TextBlock
        {
            Text = isUser ? "MELODY" : "OBLIVION",
            FontSize = 10,
            FontWeight = FontWeights.SemiBold,
            Foreground = isUser ? Brushes.Plum : new SolidColorBrush(Color.FromRgb(178, 145, 207)),
            Margin = new Thickness(4, 0, 4, 6)
        });

        var text = new TextBlock
        {
            Text = content,
            TextWrapping = TextWrapping.Wrap,
            FontSize = 14,
            LineHeight = 21,
            Foreground = new SolidColorBrush(Color.FromRgb(239, 237, 245))
        };
        var bubble = new Border
        {
            Background = isUser
                ? new SolidColorBrush(Color.FromRgb(49, 38, 65))
                : new SolidColorBrush(Color.FromRgb(30, 32, 44)),
            BorderBrush = new SolidColorBrush(Color.FromRgb(48, 49, 64)),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(13),
            Padding = new Thickness(15, 11, 15, 11),
            Child = text
        };
        wrapper.Children.Add(bubble);
        MessagesPanel.Children.Add(wrapper);
        MessagesScroll.ScrollToEnd();
        return text;
    }

    private void SetStatus(string value, bool online)
    {
        StatusText.Text = value;
        StatusDot.Fill = online
            ? new SolidColorBrush(Color.FromRgb(90, 190, 133))
            : new SolidColorBrush(Color.FromRgb(214, 163, 74));
    }

    private async void SendButton_Click(object sender, RoutedEventArgs e) => await SendAsync();

    private async void MessageInput_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key != Key.Enter || Keyboard.Modifiers.HasFlag(ModifierKeys.Shift)) return;
        e.Handled = true;
        await SendAsync();
    }

    private void StopButton_Click(object sender, RoutedEventArgs e) => _requestCancellation?.Cancel();

    private async Task SendAsync()
    {
        if (_isSending) return;
        var text = MessageInput.Text.Trim();
        if (text.Length == 0) return;
        if (text.Length > 8000)
        {
            AddBubble("assistant", "That message is too long. Please keep a single message under 8,000 characters.");
            return;
        }

        MessageInput.Clear();
        _history.Add(new ChatMessage("user", text));
        SaveHistory();
        AddBubble("user", text);

        var assistantBubble = AddBubble("assistant", "");
        var answer = new StringBuilder();
        _isSending = true;
        _requestCancellation = new CancellationTokenSource();
        SendButton.IsEnabled = false;
        StopButton.Visibility = Visibility.Visible;
        SetStatus("Thinking", true);

        try
        {
            var recent = BuildContext();
            var payload = JsonSerializer.Serialize(new { messages = recent });
            using var request = new HttpRequestMessage(HttpMethod.Post, $"{ApiBase}/chat")
            {
                Content = new StringContent(payload, Encoding.UTF8, "application/json")
            };
            using var response = await Http.SendAsync(
                request, HttpCompletionOption.ResponseHeadersRead, _requestCancellation.Token);

            if (!response.IsSuccessStatusCode)
            {
                var errorBody = await response.Content.ReadAsStringAsync(_requestCancellation.Token);
                assistantBubble.Text = ReadError(errorBody, (int)response.StatusCode);
                SetStatus("Service unavailable", false);
                return;
            }

            await using var stream = await response.Content.ReadAsStreamAsync(_requestCancellation.Token);
            using var reader = new StreamReader(stream);
            while (await reader.ReadLineAsync(_requestCancellation.Token) is { } line)
            {
                if (!line.StartsWith("data:", StringComparison.Ordinal)) continue;
                var data = line[5..].Trim();
                if (data == "[DONE]") break;
                var delta = ExtractText(data);
                if (delta.Length == 0) continue;
                answer.Append(delta);
                assistantBubble.Text = answer.ToString();
                MessagesScroll.ScrollToEnd();
            }

            if (answer.Length == 0)
                assistantBubble.Text = "I didn't receive a response. Please try again.";
            else
            {
                _history.Add(new ChatMessage("assistant", answer.ToString()));
                SaveHistory();
            }
            SetStatus("Online", true);
        }
        catch (OperationCanceledException)
        {
            if (answer.Length > 0)
            {
                _history.Add(new ChatMessage("assistant", answer.ToString()));
                SaveHistory();
                assistantBubble.Text = answer + "\n\n[Response stopped]";
            }
            else
            {
                assistantBubble.Text = "Response stopped.";
            }
            SetStatus("Online", true);
        }
        catch (Exception ex)
        {
            assistantBubble.Text = "I couldn't reach the chat service. Check your internet connection and try again.";
            SetStatus("Connection problem", false);
            System.Diagnostics.Debug.WriteLine(ex);
        }
        finally
        {
            _requestCancellation?.Dispose();
            _requestCancellation = null;
            _isSending = false;
            SendButton.IsEnabled = true;
            StopButton.Visibility = Visibility.Collapsed;
            MessageInput.Focus();
        }
    }

    private object[] BuildContext()
    {
        var selected = new List<ChatMessage>();
        var totalCharacters = 0;
        foreach (var message in _history.AsEnumerable().Reverse().Take(20))
        {
            if (totalCharacters + message.Content.Length > 11000) break;
            selected.Add(message);
            totalCharacters += message.Content.Length;
        }
        selected.Reverse();
        return selected.Select(message => (object)new { role = message.Role, content = message.Content }).ToArray();
    }

    private static string ExtractText(string data)
    {
        try
        {
            using var document = JsonDocument.Parse(data);
            var root = document.RootElement;
            if (root.TryGetProperty("response", out var response) && response.ValueKind == JsonValueKind.String)
                return response.GetString() ?? string.Empty;
            if (root.TryGetProperty("choices", out var choices) && choices.ValueKind == JsonValueKind.Array && choices.GetArrayLength() > 0)
            {
                var choice = choices[0];
                if (choice.TryGetProperty("delta", out var delta) &&
                    delta.TryGetProperty("content", out var content) && content.ValueKind == JsonValueKind.String)
                    return content.GetString() ?? string.Empty;
                if (choice.TryGetProperty("text", out var text) && text.ValueKind == JsonValueKind.String)
                    return text.GetString() ?? string.Empty;
            }
        }
        catch (JsonException)
        {
            // Ignore malformed or non-text stream events.
        }
        return string.Empty;
    }

    private static string ReadError(string body, int statusCode)
    {
        try
        {
            using var document = JsonDocument.Parse(body);
            if (document.RootElement.TryGetProperty("error", out var error))
            {
                if (error.ValueKind == JsonValueKind.String) return error.GetString() ?? "The chat service returned an error.";
                if (error.TryGetProperty("message", out var message)) return message.GetString() ?? "The chat service returned an error.";
            }
        }
        catch (JsonException) { }
        return statusCode == 429
            ? "The service is busy. Wait a moment and try again."
            : $"The chat service returned an error ({statusCode}). Please try again.";
    }

    private void Window_Closing(object? sender, System.ComponentModel.CancelEventArgs e)
    {
        _requestCancellation?.Cancel();
        SaveHistory();
    }
}

public sealed class ChatMessage
{
    public string Role { get; set; } = "user";
    public string Content { get; set; } = string.Empty;
    public DateTimeOffset CreatedAt { get; set; } = DateTimeOffset.UtcNow;

    public ChatMessage() { }

    public ChatMessage(string role, string content)
    {
        Role = role;
        Content = content;
    }
}
