from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # ARGOMENTI
    mock_mode_arg = DeclareLaunchArgument('mock_mode', default_value='false')
    use_vlm_mock_arg = DeclareLaunchArgument('use_vlm_on_mock', default_value='true')

    # 1. LLMManagerNode (STESSO TERMINALE)
    llm_manager_node = Node(
        package='pepper_ai',
        executable='llm_manager',
        name='llm_manager_node',
        output='screen',
        parameters=[{
            'mock_mode': LaunchConfiguration('mock_mode'),
            'use_vlm_on_mock': LaunchConfiguration('use_vlm_on_mock')
        }]
    )

    # 2. AGENT (COMMENTATO)
    '''
    agent_node = Node(
        package='pepper_ai',
        executable='agent',
        name='agent',
        output='screen',
        parameters=[{
            'mock_mode': LaunchConfiguration('mock_mode'),
            'use_vlm_on_mock': LaunchConfiguration('use_vlm_on_mock')
        }]
    )
    '''

    # 3. SupervisorNode (STESSO TERMINALE)
    supervisor_node = Node(
        package='pepper_ai',
        executable='supervisor',
        name='supervisor_node',
        output='screen',
        parameters=[{
            'mock_mode': LaunchConfiguration('mock_mode'),
            'use_vlm_on_mock': LaunchConfiguration('use_vlm_on_mock')
        }]
    )

    return LaunchDescription([
        mock_mode_arg,
        use_vlm_mock_arg,
        llm_manager_node,
        supervisor_node
        # agent_node  # COMMENTATO
    ])
