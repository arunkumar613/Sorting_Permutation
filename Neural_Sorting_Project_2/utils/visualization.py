"""
Advanced visualization utilities for the AI Sorting Intelligence Dashboard.
Includes attention heatmaps, ranking visualizations, and comparisons.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def create_ranking_visualization(original_input, sorted_output, permutation):
    """
    Create a Plotly visualization showing input, permutation, and sorted output.
    
    Args:
        original_input: list of original values
        sorted_output: list of sorted values
        permutation: predicted permutation indices
    
    Returns:
        Plotly figure object
    """
    original_input = list(original_input)
    sorted_output = list(sorted_output)
    
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=(
            "Original Input",
            "Permutation Indices",
            "Sorted Output (Ranking)"
        ),
        specs=[[{"type": "bar"}], [{"type": "bar"}], [{"type": "bar"}]]
    )
    
    # Original input
    fig.add_trace(
        go.Bar(
            x=list(range(len(original_input))),
            y=original_input,
            marker=dict(color="lightblue", line=dict(color="blue", width=2)),
            name="Original",
            text=original_input,
            textposition="outside"
        ),
        row=1, col=1
    )
    
    # Permutation indices
    fig.add_trace(
        go.Bar(
            x=list(range(len(permutation))),
            y=permutation,
            marker=dict(color="lightcoral", line=dict(color="red", width=2)),
            name="Permutation",
            text=permutation,
            textposition="outside"
        ),
        row=2, col=1
    )
    
    # Sorted output with ranking
    ranking_labels = [f"Rank {i+1}" for i in range(len(sorted_output))]
    fig.add_trace(
        go.Bar(
            x=ranking_labels,
            y=sorted_output,
            marker=dict(color="lightgreen", line=dict(color="green", width=2)),
            name="Sorted",
            text=sorted_output,
            textposition="outside"
        ),
        row=3, col=1
    )
    
    fig.update_layout(
        height=900,
        showlegend=False,
        title_text="<b>AI Sorting Intelligence: Input → Permutation → Ranking</b>",
        hovermode="x unified"
    )
    
    fig.update_yaxes(title_text="Values", row=1, col=1)
    fig.update_yaxes(title_text="Index", row=2, col=1)
    fig.update_yaxes(title_text="Values", row=3, col=1)
    
    return fig


def create_attention_heatmap(attention_weights, title="Attention Weights"):
    """
    Create attention heatmap visualization.
    
    Args:
        attention_weights: numpy array of shape (seq_len, seq_len)
        title: title for the heatmap
    
    Returns:
        Plotly figure object
    """
    attention_weights = np.array(attention_weights)
    
    fig = go.Figure(data=go.Heatmap(
        z=attention_weights,
        colorscale="Viridis",
        hovertemplate="Position %{x} → Position %{y}: %{z:.3f}<extra></extra>"
    ))
    
    fig.update_layout(
        title=f"<b>{title}</b>",
        xaxis_title="Target Position",
        yaxis_title="Source Position",
        height=600,
        width=700
    )
    
    return fig


def create_algorithm_comparison(input_data, ai_perm, classical_results):
    """
    Compare AI permutation with classical algorithms.
    
    Args:
        input_data: original input array
        ai_perm: AI model's predicted permutation
        classical_results: dict with keys like 'quicksort', 'mergesort', etc.
                         each containing the permutation from that algorithm
    
    Returns:
        Plotly figure object
    """
    input_data = list(input_data)
    
    # Generate sorted arrays for each algorithm
    ai_sorted = [input_data[int(i)] for i in ai_perm]
    
    algorithms = ["AI Transformer"]
    sorted_results = [ai_sorted]
    
    for algo_name, algo_perm in classical_results.items():
        algorithms.append(algo_name.title())
        sorted_results.append([input_data[int(i)] for i in algo_perm])
    
    fig = go.Figure()
    
    colors = ["purple", "blue", "orange", "green", "red"]
    
    for idx, (algo, sorted_arr) in enumerate(zip(algorithms, sorted_results)):
        fig.add_trace(go.Bar(
            name=algo,
            x=list(range(len(sorted_arr))),
            y=sorted_arr,
            marker_color=colors[idx % len(colors)],
            text=sorted_arr,
            textposition="outside"
        ))
    
    fig.update_layout(
        title="<b>Algorithm Comparison: Final Sorted Output</b>",
        xaxis_title="Position",
        yaxis_title="Value",
        barmode="group",
        height=500,
        hovermode="x unified"
    )
    
    return fig


def create_performance_comparison(input_size, ai_time, classical_times):
    """
    Compare execution times.
    
    Args:
        input_size: size of input
        ai_time: execution time for AI model
        classical_times: dict with algorithm names and execution times
    
    Returns:
        Plotly figure object
    """
    algorithms = ["AI Transformer"] + list(classical_times.keys())
    times = [ai_time] + list(classical_times.values())
    
    colors_map = {
        "AI Transformer": "purple",
        "quicksort": "blue",
        "mergesort": "orange",
        "heapsort": "green",
        "bubblesort": "red"
    }
    
    colors = [colors_map.get(algo, "gray") for algo in algorithms]
    
    fig = go.Figure(data=[
        go.Bar(
            x=algorithms,
            y=times,
            marker_color=colors,
            text=[f"{t:.4f}ms" for t in times],
            textposition="outside"
        )
    ])
    
    fig.update_layout(
        title=f"<b>Execution Time Comparison (Input Size: {input_size})</b>",
        xaxis_title="Algorithm",
        yaxis_title="Time (milliseconds)",
        height=500,
        showlegend=False,
        hovermode="x"
    )
    
    return fig


def create_ranking_table(original_input, sorted_output, permutation):
    """
    Create a formatted table for task ranking.
    
    Args:
        original_input: list of original values
        sorted_output: list of sorted values
        permutation: permutation indices
    
    Returns:
        dict with table data suitable for Streamlit
    """
    ranking_data = []
    for rank, (value, original_idx) in enumerate(
        zip(sorted_output, [int(p) for p in permutation]), 1
    ):
        ranking_data.append({
            "Rank": rank,
            "Original Index": original_idx,
            "Priority Score": value,
            "Status": "Execute"
        })
    
    return ranking_data


def create_input_output_comparison(original_input, sorted_output):
    """
    Create visual comparison between input and output using Plotly scatter.
    
    Args:
        original_input: list of original values
        sorted_output: list of sorted values
    
    Returns:
        Plotly figure object
    """
    x_pos = list(range(len(original_input)))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=x_pos,
        y=original_input,
        mode='markers+lines',
        name='Original Input',
        marker=dict(size=10, color='blue'),
        line=dict(color='blue', width=2, dash='dash')
    ))
    
    fig.add_trace(go.Scatter(
        x=x_pos,
        y=sorted_output,
        mode='markers+lines',
        name='Sorted Output',
        marker=dict(size=10, color='green'),
        line=dict(color='green', width=2)
    ))
    
    fig.update_layout(
        title="<b>Input vs Output Visualization</b>",
        xaxis_title="Position",
        yaxis_title="Value",
        height=500,
        hovermode="x unified"
    )
    
    return fig


def create_task_priority_chart(tasks_dict, sorted_indices):
    """
    Create a task priority chart with execution order.
    
    Args:
        tasks_dict: dict with task names and priority scores
        sorted_indices: permutation indices showing execution order
    
    Returns:
        Plotly figure object
    """
    task_names = list(tasks_dict.keys())
    task_scores = list(tasks_dict.values())
    
    # Reorder by sorted indices
    sorted_names = [task_names[int(i)] for i in sorted_indices]
    sorted_scores = [task_scores[int(i)] for i in sorted_indices]
    
    fig = go.Figure(data=[
        go.Bar(
            x=sorted_names,
            y=sorted_scores,
            marker=dict(
                color=sorted_scores,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Priority")
            ),
            text=[f"{score:.1f}" for score in sorted_scores],
            textposition="outside"
        )
    ])
    
    fig.update_layout(
        title="<b>Task Priority Ranking (Optimized Execution Order)</b>",
        xaxis_title="Tasks",
        yaxis_title="Priority Score",
        height=500,
        showlegend=False,
        hovermode="x"
    )
    
    return fig
