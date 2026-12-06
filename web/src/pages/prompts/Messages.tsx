import type { ChatMessage } from '../../api'

/** Chat messages with a role label each. */
export function Messages({ messages }: { messages: ChatMessage[] }) {
  return (
    <div className="prompt-messages">
      {messages.map((message, i) => (
        <div key={i} className={`prompt-message ${message.role}`}>
          <span className="prompt-role">{message.role}</span>
          <pre>{message.content}</pre>
        </div>
      ))}
    </div>
  )
}
